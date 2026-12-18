const std = @import("std");
const probs_api = @import("probs_api");

const gpa = std.heap.c_allocator;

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
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const arena_alloc = arena.allocator();

    const p = probs_api.probs(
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
