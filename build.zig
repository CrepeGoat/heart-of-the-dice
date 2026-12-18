// https://codeberg.org/mwaddoups/zig-python-base
const std = @import("std");

pub fn build(b: *std.Build) void {
    const wasm_target = b.resolveTargetQuery(.{
        .cpu_arch = .wasm32,
        .os_tag = .freestanding,
    });
    const optimize = b.standardOptimizeOption(.{});
    const wasm_distr = b.createModule(.{
        .root_source_file = b.path("src/distr.zig"),
        .target = wasm_target,
        .optimize = optimize,
        .single_threaded = true,
    });
    const wasm_probs = b.createModule(.{
        .root_source_file = b.path("src/probs_api.zig"),
        .target = wasm_target,
        .optimize = optimize,
        .single_threaded = true,
        .imports = &.{.{ .name = "distr", .module = wasm_distr }},
    });
    const wasm = b.addExecutable(.{
        .name = "distr",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/wasmodule.zig"),
            .target = wasm_target,
            .optimize = optimize,
            .single_threaded = true,
            .imports = &.{.{ .name = "probs_api", .module = wasm_probs }},
        }),
    });
    wasm.entry = .disabled;
    wasm.rdynamic = true;
    wasm.export_memory = true;
    const install_wasm = b.addInstallArtifact(wasm, .{});
    const wasm_step = b.step("wasm", "Build the browser WebAssembly module");
    wasm_step.dependOn(&install_wasm.step);
}
