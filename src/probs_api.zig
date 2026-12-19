const std = @import("std");
const builtin = @import("builtin");
const distr = @import("distr");

pub fn ProbDistribution(comptime Offset: type) type {
    return distr.SequenceWithOffset(Offset, f64);
}

test "rogue failure" {
    const allocator = std.testing.allocator;
    _ = probs(i32, u64, allocator, 20, 1, 16, true) catch return;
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
