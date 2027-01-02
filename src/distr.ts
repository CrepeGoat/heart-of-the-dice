import type { DiceConfiguration } from './configuration';

export type Instruction =
    | { op: 'die'; faces: number }
    | { op: 'repeat'; keep: number; drop: number; dropHigh: boolean }
    | { op: 'bias'; bias: number }
    | { op: 'sum'; count: number };

interface DistrExports extends WebAssembly.Exports {
    memory: WebAssembly.Memory;
    calc_probs(): number;
    alloc_input(len: number): boolean;
    clear_input(): void;
    input_dn(n: number): void;
    input_repeat_last(keep: number, drop: number, dropHigh: boolean): void;
    input_bias_last(bias: number): void;
    input_sum_last_n(n: number): void;
    pmf_ptr(): number;
    cdf_ptr(): number;
    ccdf_ptr(): number;
    result_len(): number;
    result_offset(): number;
    free_result(): void;
}

function validateUnsigned(n: number) {
    if (!Number.isInteger(n) || n < 0 || n > 0x7fffffff)
        throw new RangeError('Expected nonnegative i32 integer');
}

function validateSigned(n: number) {
    if (!Number.isInteger(n) || n < -0x80000000 || n > 0x7fffffff)
        throw new RangeError('Expected signed i32 integer');
}

export function compileConfiguration(
    config: DiceConfiguration,
): Instruction[] {
    if (config.groups.length === 0)
        throw new Error('At least one dice group is required');

    const program: Instruction[] = [];

    for (const { faces, keep, drop } of config.groups) {
        if (faces === 1) {
            validateSigned(keep);

            if (drop !== 0)
                throw new Error('Cannot drop modifier dice');

            program.push(
                { op: 'die', faces: 1 },
                { op: 'repeat', keep: 0, drop: 0, dropHigh: false },
                { op: 'bias', bias: keep },
            );
        } else {
            program.push(
                { op: 'die', faces },
                {
                    op: 'repeat',
                    keep,
                    drop: Math.abs(drop),
                    dropHigh: drop > 0,
                },
            );
        }
    }

    if (config.groups.length > 1) {
        program.push({
            op: 'sum',
            count: config.groups.length,
        });
    }

    return program;
}

export async function loadDistributionModule() {
    const response = await fetch(
        `${import.meta.env.BASE_URL}distr.wasm`,
    );

    if (!response.ok)
        throw new Error(`WASM fetch failed: ${response.status}`);

    const { instance } = await WebAssembly.instantiate(
        await response.arrayBuffer(),
    );

    const wasm = instance.exports as DistrExports;

    function input(instruction: Instruction) {
        switch (instruction.op) {
            case 'die':
                validateUnsigned(instruction.faces);
                wasm.input_dn(instruction.faces);
                break;

            case 'repeat':
                validateUnsigned(instruction.keep);
                validateUnsigned(instruction.drop);

                wasm.input_repeat_last(
                    instruction.keep,
                    instruction.drop,
                    instruction.dropHigh,
                );
                break;

            case 'bias':
                validateSigned(instruction.bias);
                wasm.input_bias_last(instruction.bias);
                break;

            case 'sum':
                validateUnsigned(instruction.count);
                wasm.input_sum_last_n(instruction.count);
                break;
        }
    }

    function calcProbs(program: readonly Instruction[]) {
        validateUnsigned(program.length);

        if (!wasm.alloc_input(program.length))
            throw new Error('Distribution input failed');

        try {
            for (const instruction of program)
                input(instruction);

            const status = wasm.calc_probs();

            if (status !== 0)
                throw new Error(
                    `Distribution calculation failed (${status})`,
                );

            try {
                const offset = wasm.result_offset();
                const len = wasm.result_len() >>> 0;

                function read(ptr: number) {
                    return new Float64Array(
                        wasm.memory.buffer,
                        ptr >>> 0,
                        len,
                    ).slice();
                }

                return {
                    offset,
                    pmf: read(wasm.pmf_ptr()),
                    cdf: read(wasm.cdf_ptr()),
                    ccdf: read(wasm.ccdf_ptr()),
                };
            } finally {
                wasm.free_result();
            }
        } finally {
            wasm.clear_input();
        }
    }

    return { calcProbs };
}
