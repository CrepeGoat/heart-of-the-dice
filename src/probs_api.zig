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

pub fn Instruction(
    comptime DiceCount: type,
    comptime Offset: type,
) type {
    return union(enum) {
        push_die: DiceCount,
        repeat_last: struct { keep: DiceCount, drop: DiceCount, drop_from_high: bool },
        bias_last: Offset,
        sum_last_n: usize,
    };
}

test compute {
    const allocator = std.testing.allocator;
    {
        const DC = u32;
        const O = i32;
        const C = u64;

        const calc_result = try compute(DC, O, C, allocator, &.{
            .{ .push_die = 3 },
            .{ .repeat_last = .{ .keep = 2, .drop = 1, .drop_from_high = true } },
            .{ .push_die = 4 },
            .{ .sum_last_n = 2 },
            .{ .bias_last = -10 },
        });
        defer calc_result.deinit(allocator);

        try std.testing.expectEqualSlices(C, &.{ 7, 16, 23, 26, 20, 11, 4, 1 }, calc_result.seq);
        try std.testing.expectEqual(@as(O, -7), calc_result.index_first);
    }

    blk: {
        const DC = u32;
        const O = i32;
        const C = u64;

        const calc_result = compute(DC, O, C, allocator, &.{
            .{ .push_die = 3 },
            .{ .repeat_last = .{ .keep = 2, .drop = 1, .drop_from_high = true } },
            // .{ .push_die = 4 },
            .{ .sum_last_n = 2 },
            .{ .bias_last = -10 },
        }) catch break :blk;

        calc_result.deinit(allocator);
        @panic("compute did not error on invalid input");
    }
}

pub fn compute(
    comptime DiceCount: type,
    comptime Offset: type,
    comptime Count: type,
    allocator: std.mem.Allocator,
    instructions: []const Instruction(DiceCount, Offset),
) !distr.SequenceWithOffset(Offset, Count) {
    const SeqWOffset = distr.SequenceWithOffset(Offset, Count);
    const CDO = distr.CountDiceOutcomes(Offset, Count);

    var distr_stack = try std.ArrayList(SeqWOffset).initCapacity(allocator, 0);
    defer distr_stack.deinit(allocator);
    errdefer for (distr_stack.items) |d| d.deinit(allocator);

    for (instructions) |instruction| switch (instruction) {
        .push_die => |faces| try distr_stack.append(allocator, try CDO.roll1dn(allocator, faces)),
        .repeat_last => |vals| {
            const keep = vals.keep;
            const drop = vals.drop;
            const drop_from_high = vals.drop_from_high;

            const d = distr_stack.last() orelse return error.InvalidInstruction;
            (distr_stack.lastPtr() orelse unreachable).* =
                if (drop == 0)
                    try CDO.rollKTimes(allocator, d, keep)
                else if (drop_from_high)
                    try CDO.rollKTimesDropHigh(allocator, d, keep, drop)
                else
                    try CDO.rollKTimesDropLow(allocator, d, keep, drop);
            defer d.deinit(allocator);
        },
        .bias_last => |bias| try (distr_stack.lastPtr() orelse return error.InvalidInstruction).*.biasBy(bias),
        .sum_last_n => |n| {
            if (n <= 0 or n > distr_stack.items.len) return error.InvalidInstruction;
            {
                const idx_first = distr_stack.items.len - n;
                var acc_ptr: *SeqWOffset = &distr_stack.items[idx_first];

                for (0..n - 1) |_| {
                    const d = distr_stack.pop() orelse unreachable;
                    defer d.deinit(allocator);
                    const sum = try acc_ptr.addDistr(allocator, d);
                    errdefer sum.deinit(allocator);
                    acc_ptr.deinit(allocator);
                    acc_ptr.* = sum;
                }
            }
        },
    };

    const result = distr_stack.pop() orelse return error.InvalidInstruction;
    if (distr_stack.items.len != 0) return error.InvalidInstruction;
    return result;
}
