const std = @import("std");
const probs = @import("probs_api");

const gpa = std.heap.wasm_allocator;

export fn calc_probs() u32 {
    free_result();

    result = blk: {
        const outcomes = probs.compute(u32, i32, u64, gpa, input.items) catch |err|
            break :blk err;

        break :blk ResultType{
            .pmf = probs.pmf(i32, u64, gpa, outcomes) catch |err| break :blk err,
            .cdf = probs.cdf(i32, u64, gpa, outcomes) catch |err| break :blk err,
            .ccdf = probs.ccdf(i32, u64, gpa, outcomes) catch |err| break :blk err,
        };
    } catch |err| return switch (err) {
        error.InvalidInstruction => 1,
        error.OutOfMemory => 2,
        error.Overflow => 3,
        error.FloatOverflow => 4,
        // error.WasmOverflow => 5,
    };
    return 0;
}

var input = std.ArrayList(probs.Instruction(u32, i32)).initCapacity(gpa, 0) catch @panic("zero-alloc failure");

export fn alloc_input(len: usize) bool {
    input.ensureTotalCapacityPrecise(gpa, len) catch return false;
    return true;
}

export fn clear_input() void {
    input.clearRetainingCapacity();
}

export fn input_dn(n: u32) void {
    input.appendAssumeCapacity(.{ .push_die = n });
}

export fn input_repeat_last(keep: u32, drop: u32, drop_from_high: bool) void {
    input.appendAssumeCapacity(
        .{ .repeat_last = .{
            .keep = keep,
            .drop = drop,
            .drop_from_high = drop_from_high,
        } },
    );
}

export fn input_bias_last(bias: i32) void {
    input.appendAssumeCapacity(.{ .bias_last = bias });
}

export fn input_sum_last_n(len: u32) void {
    input.appendAssumeCapacity(.{ .sum_last_n = len });
}

const Distr = probs.ProbDistribution(i32);
const ResultType = struct { pmf: Distr, cdf: Distr, ccdf: Distr };
var result: ?ResultType = null;

export fn pmf_ptr() usize {
    return if (result) |r| @intFromPtr(r.pmf.seq.ptr) else 0;
}

export fn cdf_ptr() usize {
    return if (result) |r| @intFromPtr(r.cdf.seq.ptr) else 0;
}

export fn ccdf_ptr() usize {
    return if (result) |r| @intFromPtr(r.ccdf.seq.ptr) else 0;
}

export fn result_len() usize {
    return if (result) |r| r.pmf.seq.len else 0;
}

export fn result_offset() i32 {
    return if (result) |r| r.pmf.index_first else 0;
}

export fn free_result() void {
    if (result) |r| {
        r.pmf.deinit(gpa);
        r.cdf.deinit(gpa);
        r.ccdf.deinit(gpa);
        result = null;
    }
}
