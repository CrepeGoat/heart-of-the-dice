const std = @import("std");
const builtin = @import("builtin");
const distr = @import("distr");

pub fn ProbDistribution(comptime Offset: type) type {
    return distr.SequenceWithOffset(Offset, f64);
}

test "rogue failure" {
    const allocator = std.testing.allocator;
    _ = pmf(i32, u64, allocator, kdnd(i32, u64, allocator, 20, 1, 16, true) catch return) catch {};
}

pub fn pmf(
    comptime Offset: type,
    comptime Count: type,
    allocator: std.mem.Allocator,
    outcomes: distr.SequenceWithOffset(Offset, Count),
) !ProbDistribution(Offset) {
    return outcomes.toPmf(f64, allocator);
}

pub fn cdf(
    comptime Offset: type,
    comptime Count: type,
    allocator: std.mem.Allocator,
    outcomes: distr.SequenceWithOffset(Offset, Count),
) !ProbDistribution(Offset) {
    return outcomes.toCdf(f64, allocator);
}

pub fn ccdf(
    comptime Offset: type,
    comptime Count: type,
    allocator: std.mem.Allocator,
    outcomes: distr.SequenceWithOffset(Offset, Count),
) !ProbDistribution(Offset) {
    return outcomes.toCcdf(f64, allocator);
}

pub fn kdnd(
    comptime Offset: type,
    comptime Count: type,
    allocator: std.mem.Allocator,
    count_faces: usize,
    count_dice_keep: usize,
    count_dice_drop: usize,
    drop_from_high: bool,
) !distr.SequenceWithOffset(Offset, Count) {
    if (count_faces == 0) {
        return error.ZeroDieFaces;
    }

    const CDO = distr.CountDiceOutcomes(Offset, Count);
    const roll1 = try CDO.roll1dn(allocator, count_faces);
    defer roll1.deinit(allocator);

    if (count_dice_drop == 0) {
        return CDO.rollKTimes(
            allocator,
            roll1,
            count_dice_keep,
        );
    } else if (drop_from_high) {
        return CDO.rollKTimesDropHigh(
            allocator,
            roll1,
            count_dice_keep,
            count_dice_drop,
        );
    } else {
        return CDO.rollKTimesDropLow(
            allocator,
            roll1,
            count_dice_keep,
            count_dice_drop,
        );
    }
}
