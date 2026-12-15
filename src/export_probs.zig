const std = @import("std");
const distr = @import("distr");

const CDO = distr.CountDiceOutcomes(c_ulonglong, isize, c_ulonglong);
pub const gpa = std.heap.c_allocator;

pub const Result = extern struct {
    distr: [*]f64,
    distr_len: usize,
    offset: c_longlong,
};

const ErrorCodes = enum(c_int) {
    success,
    fail,
};

pub export fn probs_exported(
    result: *Result,
    count_faces: c_ulonglong,
    count_dice_keep: c_ulonglong,
    count_dice_drop: c_ulonglong,
    drop_from_high: bool,
) ErrorCodes {
    const p = probs(
        count_faces,
        count_dice_keep,
        count_dice_drop,
        drop_from_high,
    ) catch return .fail;

    @memcpy(result.*.distr, p.seq);
    result.*.distr_len = p.seq.len;
    result.*.offset = p.index_first;
    return .success;
}

pub fn probs(
    count_faces: c_ulonglong,
    count_dice_keep: c_ulonglong,
    count_dice_drop: c_ulonglong,
    drop_from_high: bool,
) !distr.SequenceWithOffset(isize, f64) {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const tmp_alloc = arena.allocator();

    const roll1 = try CDO.roll1dn(tmp_alloc, @intCast(count_faces));
    defer roll1.deinit(tmp_alloc);

    const roll_kdn = try blk: {
        if (count_dice_drop == 0) {
            break :blk CDO.rollKTimes(
                tmp_alloc,
                roll1,
                count_dice_keep,
            );
        } else if (drop_from_high) {
            break :blk CDO.rollKTimesDropHigh(
                tmp_alloc,
                roll1,
                count_dice_keep,
                count_dice_drop,
            );
        } else {
            break :blk CDO.rollKTimesDropLow(
                tmp_alloc,
                roll1,
                count_dice_keep,
                count_dice_drop,
            );
        }
    };
    defer roll_kdn.deinit(tmp_alloc);

    return roll_kdn.toProb(f64, gpa);
}
