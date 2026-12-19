// https://codeberg.org/mwaddoups/zig-python-base
const std = @import("std");

pub fn build(b: *std.Build) void {
    {
        const wasm_target = b.resolveTargetQuery(.{
            .cpu_arch = .wasm32,
            .os_tag = .freestanding,
        });
        const optimize = b.standardOptimizeOption(.{});
        const mod_distr = b.createModule(.{
            .root_source_file = b.path("src/distr.zig"),
            .target = wasm_target,
            .optimize = optimize,
            .single_threaded = true,
        });
        const mod_probs = b.createModule(.{
            .root_source_file = b.path("src/probs_api.zig"),
            .target = wasm_target,
            .optimize = optimize,
            .single_threaded = true,
            .imports = &.{.{ .name = "distr", .module = mod_distr }},
        });
        const mod_wasmmodule = b.createModule(.{
            .root_source_file = b.path("src/wasmodule.zig"),
            .target = wasm_target,
            .optimize = optimize,
            .single_threaded = true,
            .imports = &.{.{ .name = "probs_api", .module = mod_probs }},
        });
        const wasm = b.addExecutable(.{
            .name = "distr",
            .root_module = mod_wasmmodule,
        });
        wasm.entry = .disabled;
        wasm.rdynamic = true;
        wasm.export_memory = true;
        const install_wasm = b.addInstallArtifact(wasm, .{});
        const wasm_step = b.step("wasm", "Build the browser WebAssembly module");
        wasm_step.dependOn(&install_wasm.step);
    }

    {
        const test_target = b.resolveTargetQuery(.{}); // native target
        const test_optimize: std.builtin.OptimizeMode = .Debug;
        const mod_distr = b.createModule(.{
            .root_source_file = b.path("src/distr.zig"),
            .target = test_target,
            .optimize = test_optimize,
            .single_threaded = true,
        });
        const mod_probs = b.createModule(.{
            .root_source_file = b.path("src/probs_api.zig"),
            .target = test_target,
            .optimize = test_optimize,
            .single_threaded = true,
            .imports = &.{.{ .name = "distr", .module = mod_distr }},
        });

        const test_step = b.step("test", "Run unit tests");
        {
            const unit_tests = b.addTest(.{ .root_module = mod_probs });
            const run_unit_tests = b.addRunArtifact(unit_tests);
            test_step.dependOn(&run_unit_tests.step);
        }
        {
            const unit_tests = b.addTest(.{ .root_module = mod_distr });
            const run_unit_tests = b.addRunArtifact(unit_tests);
            test_step.dependOn(&run_unit_tests.step);
        }
    }
}
