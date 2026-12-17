const std = @import("std");
const builtin = @import("builtin");
const distr = @import("distr");

pub const Result = extern struct {
    distr: [*]f64,
    distr_len: usize,
    offset: isize,
};

const ErrorCodes = enum(c_int) {
    success,
    fail,
};

pub export fn probs_exported(
    result: *Result,
    count_faces: usize,
    count_dice_keep: usize,
    count_dice_drop: usize,
    drop_from_high: bool,
) ErrorCodes {
    const gpa = if (builtin.target.cpu.arch == .wasm32)
        std.heap.wasm_allocator
    else
        std.heap.c_allocator;

    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const arena_alloc = arena.allocator();

    const p = probs(
        isize,
        u64,
        arena_alloc,
        count_faces,
        count_dice_keep,
        count_dice_drop,
        drop_from_high,
    ) catch return .fail;
    defer p.deinit(arena_alloc);

    @memcpy(result.*.distr, p.seq);
    result.*.distr_len = p.seq.len;
    result.*.offset = p.index_first;
    return .success;
}

pub fn ProbDistribution(comptime Offset: type) type {
    return distr.SequenceWithOffset(Offset, f64);
}

pub fn probs(
    comptime Offset: type,
    comptime Count: type,
    allocator: std.mem.Allocator,
    count_faces: usize,
    count_dice_keep: usize,
    count_dice_drop: usize,
    drop_from_high: bool,
) !ProbDistribution(Offset) {
    if (count_faces == 0) {
        return error.ZeroDieFaces;
    }

    const CDO = distr.CountDiceOutcomes(Offset, Count);
    const roll1 = try CDO.roll1dn(allocator, count_faces);
    defer roll1.deinit(allocator);

    const roll_kdn = try blk: {
        if (count_dice_drop == 0) {
            break :blk CDO.rollKTimes(
                allocator,
                roll1,
                count_dice_keep,
            );
        } else if (drop_from_high) {
            break :blk CDO.rollKTimesDropHigh(
                allocator,
                roll1,
                count_dice_keep,
                count_dice_drop,
            );
        } else {
            break :blk CDO.rollKTimesDropLow(
                allocator,
                roll1,
                count_dice_keep,
                count_dice_drop,
            );
        }
    };
    defer roll_kdn.deinit(allocator);

    return roll_kdn.toProb(f64, allocator);
}
