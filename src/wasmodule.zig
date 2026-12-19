const std = @import("std");
const probs = @import("probs_api");

const gpa = std.heap.wasm_allocator;
// One outstanding result per WASM instance.
const Distr = probs.ProbDistribution(i32);
const ResultType = struct { pmf: Distr, cdf: Distr, ccdf: Distr };
var result: ?ResultType = null;

export fn calc_probs(
    faces: u32,
    keep: u32,
    drop: u32,
    drop_from_high: bool,
) u32 {
    free_result();
    result = blk: {
        const outcomes = probs.kdnd(
            i32,
            u64,
            gpa,
            std.math.cast(usize, faces) orelse break :blk error.WasmOverflow,
            std.math.cast(usize, keep) orelse break :blk error.WasmOverflow,
            std.math.cast(usize, drop) orelse break :blk error.WasmOverflow,
            drop_from_high,
        ) catch |err| break :blk err;

        break :blk ResultType{
            .pmf = probs.pmf(i32, u64, gpa, outcomes) catch |err| break :blk err,
            .cdf = probs.cdf(i32, u64, gpa, outcomes) catch |err| break :blk err,
            .ccdf = probs.ccdf(i32, u64, gpa, outcomes) catch |err| break :blk err,
        };
    } catch |err| return switch (err) {
        error.ZeroDieFaces => 1,
        error.OutOfMemory => 2,
        error.Overflow => 3,
        error.FloatOverflow => 4,
        error.WasmOverflow => 5,
    };
    return 0;
}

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
