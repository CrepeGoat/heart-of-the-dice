// https://docs.python.org/3/extending/newtypes_tutorial.html

const py = @import("py");
const std = @import("std");
const export_probs = @import("export_probs");

const gpa = std.heap.c_allocator;

pub export fn PyInit_pydistr() ?*py.PyObject {
    return py.PyModule_Create(@as(
        [*c]py.PyModuleDef,
        @ptrCast(@constCast(&module)),
    ));
}

var module = py.PyModuleDef{
    .m_base = PyModuleDef_HEAD_INIT,
    .m_name = "pydistr",
    .m_doc = "A single-function module for calculating dice roll distributions.",
    .m_methods = @ptrCast(@constCast(&methods)),
};

var methods = [_]py.PyMethodDef{
    .{
        .ml_name = "calc_probs",
        .ml_meth = &py_calc_probs,
        .ml_flags = py.METH_VARARGS,
        .ml_doc = "Calculate distribution for a given dice roll.",
    },
    .{},
};

pub export fn py_calc_probs(
    self: [*c]py.PyObject,
    args: [*c]py.PyObject,
) ?*py.PyObject {
    if (py_calc_probs_inner(self, args)) |result| return result else |err| switch (err) {
        error.Handled => return null,
        error.OutOfMemory => {
            // https://docs.python.org/3/c-api/exceptions.html#c.PyErr_NoMemory
            return py.PyErr_NoMemory();
        },
        error.ZeroDieFaces => {
            // https://docs.python.org/3/c-api/exceptions.html#c.PyErr_SetString
            // https://docs.python.org/3/c-api/exceptions.html#c.PyExc_ValueError
            py.PyErr_SetString(
                py.PyExc_ValueError,
                "must specify a non-zero number of sides on the die",
            );
            return null;
        },
        error.PyOverflowErrorFaces => {
            // https://docs.python.org/3/c-api/arg.html#numbers
            // https://docs.python.org/3/c-api/exceptions.html#c.PyErr_SetString
            // https://docs.python.org/3/c-api/exceptions.html#c.PyExc_OverflowError
            py.PyErr_SetString(
                py.PyExc_OverflowError,
                "dice face count input is too large to store in underlying C type",
            );
            return null;
        },
        error.PyOverflowErrorKeep => {
            // https://docs.python.org/3/c-api/arg.html#numbers
            // https://docs.python.org/3/c-api/exceptions.html#c.PyErr_SetString
            // https://docs.python.org/3/c-api/exceptions.html#c.PyExc_OverflowError
            py.PyErr_SetString(
                py.PyExc_OverflowError,
                "dice keep count input is too large to store in underlying C type",
            );
            return null;
        },
        error.PyOverflowErrorDrop => {
            // https://docs.python.org/3/c-api/arg.html#numbers
            // https://docs.python.org/3/c-api/exceptions.html#c.PyErr_SetString
            // https://docs.python.org/3/c-api/exceptions.html#c.PyExc_OverflowError
            py.PyErr_SetString(
                py.PyExc_OverflowError,
                "dice drop count input is too large to store in underlying C type",
            );
            return null;
        },
        error.Overflow => {
            // https://docs.python.org/3/c-api/exceptions.html#c.PyErr_SetString
            // https://docs.python.org/3/c-api/exceptions.html#c.PyExc_OverflowError
            py.PyErr_SetString(
                py.PyExc_OverflowError,
                "results are too large for integer type",
            );
            return null;
        },
        error.FloatOverflow => {
            // https://docs.python.org/3/c-api/exceptions.html#c.PyErr_SetString
            // https://docs.python.org/3/c-api/exceptions.html#c.PyExc_OverflowError
            py.PyErr_SetString(
                py.PyExc_OverflowError,
                "results are too large for floating-point type",
            );
            return null;
        },
    }
}

fn py_calc_probs_inner(
    self: [*c]py.PyObject,
    args: [*c]py.PyObject,
) !*py.PyObject {
    _ = self;
    var count_faces: py.Py_ssize_t = undefined;
    var count_dice_keep: py.Py_ssize_t = undefined;
    // initialize optional args to their defaults
    // https://docs.python.org/3/c-api/arg.html#other-objects
    var count_dice_drop: py.Py_ssize_t = 0;
    var drop_from_high: bool = false;

    if (py.PyArg_ParseTuple(
        args,
        "nn|np",
        &count_faces,
        &count_dice_keep,
        &count_dice_drop,
        &drop_from_high,
    ) == 0) {
        return error.Handled;
    }

    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const arena_alloc = arena.allocator();
    const result = try export_probs.probs(
        py.Py_ssize_t,
        u64,
        arena_alloc,
        std.math.cast(usize, count_faces) orelse return error.PyOverflowErrorFaces,
        std.math.cast(usize, count_dice_keep) orelse return error.PyOverflowErrorKeep,
        std.math.cast(usize, count_dice_drop) orelse return error.PyOverflowErrorDrop,
        drop_from_high,
    );
    defer result.deinit(arena_alloc);

    const py_probs = py.PyTuple_New(@intCast(result.seq.len));
    errdefer py.Py_DecRef(py_probs);

    for (result.seq, 0..) |prob, i| {
        const py_prob = py.Py_BuildValue("d", prob);
        if (py.PyTuple_SetItem(py_probs, @intCast(i), py_prob) != 0) {
            return error.Handled;
        }
    }
    return py.Py_BuildValue("(nN)", result.index_first, py_probs);
}

pub const PyModuleDef_HEAD_INIT: py.PyModuleDef_Base = .{
    .ob_base = PyObject_HEAD_INIT_NULL,
    .m_init = null,
    .m_index = 0,
    .m_copy = null,
};
pub const PyVarObject_HEAD_INIT_NULL_0: py.PyVarObject = .{
    .ob_base = PyObject_HEAD_INIT_NULL,
    .ob_size = 0,
};
pub const PyObject_HEAD_INIT_NULL: py.PyObject = .{};
