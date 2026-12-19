const std = @import("std");
const probs = @import("probs_api");

const gpa = std.heap.wasm_allocator;
// One outstanding result per WASM instance.
const Distribution = probs.ProbDistribution(i32);
var result: ?Distribution = null;

export fn calc_probs(
    faces: u32,
    keep: u32,
    drop: u32,
    drop_from_high: bool,
) u32 {
    free_result();
    result = blk: {
        break :blk probs.probs(i32, u64, gpa, probs.kdnd(
            i32,
            u64,
            gpa,
            std.math.cast(usize, faces) orelse break :blk error.WasmOverflow,
            std.math.cast(usize, keep) orelse break :blk error.WasmOverflow,
            std.math.cast(usize, drop) orelse break :blk error.WasmOverflow,
            drop_from_high,
        ) catch |err| break :blk err);
    } catch |err| return switch (err) {
        error.ZeroDieFaces => 1,
        error.OutOfMemory => 2,
        error.Overflow => 3,
        error.FloatOverflow => 4,
        error.WasmOverflow => 5,
    };
    return 0;
}

export fn result_ptr() usize {
    return if (result) |r| @intFromPtr(r.seq.ptr) else 0;
}

export fn result_len() usize {
    return if (result) |r| r.seq.len else 0;
}

export fn result_offset() i32 {
    return if (result) |r| r.index_first else 0;
}

export fn free_result() void {
    if (result) |r| r.deinit(gpa);
    result = null;
}
