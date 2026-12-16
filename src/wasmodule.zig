const std = @import("std");
const probs = @import("export_probs");

// One outstanding result per WASM instance.
const Distribution = probs.Distribution;
var result: ?Distribution = null;

export fn free_result() void {
    if (result) |r| r.deinit(probs.gpa);
    result = null;
}

export fn calc_probs(faces: u32, keep: u32, drop: u32, drop_high: u32) u32 {
    free_result();
    // Protect the existing signed wasm32 offsets and dice-count conversions.
    const limit = std.math.maxInt(i32);
    if (faces == 0 or faces > limit or
        @as(u64, keep) + drop >= limit or
        @as(u64, faces) * keep >= limit or drop_high > 1) return 1;
    result = probs.probs(faces, keep, drop, drop_high != 0) catch return 2;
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
