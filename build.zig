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
        .root_source_file = b.path("src/export_probs.zig"),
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
            .imports = &.{.{ .name = "export_probs", .module = wasm_probs }},
        }),
    });
    wasm.entry = .disabled;
    wasm.rdynamic = true;
    wasm.export_memory = true;
    const install_wasm = b.addInstallArtifact(wasm, .{});
    const wasm_step = b.step("wasm", "Build the browser WebAssembly module");
    wasm_step.dependOn(&install_wasm.step);

    const target = b.standardTargetOptions(.{});
    const pyhpath = b.option(
        std.Build.LazyPath,
        "pyhpath",
        "The directory containing Python.h for the given CPython instance",
    );

    const python_h = b.addTranslateC(.{
        .root_source_file = b.path("src/py.h"),
        .target = target,
        .optimize = optimize,
    });
    if (pyhpath) |pp| {
        python_h.addIncludePath(pp);
    }

    const mod_distr = b.addModule(
        "distr",
        .{
            .root_source_file = b.path("src/distr.zig"),
            .target = target,
            .optimize = optimize,
            .single_threaded = true,
        },
    );
    const mod_export_probs = b.addModule(
        "export_probs",
        .{
            .root_source_file = b.path("src/export_probs.zig"),
            .target = target,
            .optimize = optimize,
            .single_threaded = true,
            .imports = &.{
                .{ .name = "distr", .module = mod_distr },
            },
            // .link_libc = true,
        },
    );
    const mod_pymodule = b.addModule(
        "pymodule",
        .{
            .root_source_file = b.path("src/pymodule.zig"),
            .target = target,
            .optimize = optimize,
            .single_threaded = true,
            .imports = &.{
                .{ .name = "py", .module = python_h.createModule() },
                .{ .name = "export_probs", .module = mod_export_probs },
            },
        },
    );

    const lib = b.addLibrary(.{
        .name = "pydistr",
        .linkage = .dynamic,
        // .version = .{ .major = 0, .minor = 1, .patch = 0 },
        .root_module = mod_pymodule,
    });
    if (target.result.os.tag == .macos) {
        lib.linker_allow_shlib_undefined = true;
    }

    b.installArtifact(lib);
}
