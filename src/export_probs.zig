const std = @import("std");
const distr = @import("distr");

const CDO = distr.CountDiceOutcomes(c_ulonglong, isize, c_ulonglong);
const gpa = std.heap.c_allocator;

pub const Result = extern struct {
    distr: []f64,
    offset: c_longlong,
};

pub export fn main(
    count_faces: c_ulonglong,
    count_dice_keep: c_ulonglong,
    count_dice_drop: c_ulonglong,
    drop_from_high: bool,
) !Result {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const tmp_alloc = arena.allocator();

    const roll1 = CDO.roll_1dn(tmp_alloc, count_faces);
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
    const probs = try roll_kdn.toProb(f64, tmp_alloc);

    const result: Result = .{
        .distr = try gpa.alloc(f64, probs.seq.len),
        .offset = @intCast(probs.index_first),
    };
    std.mem.copyForwards(f64, result.distr, probs.seq);

    return result;
}
