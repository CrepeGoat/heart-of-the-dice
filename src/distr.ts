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

export async function loadDistributionModule() {
    const response = await fetch(`${import.meta.env.BASE_URL}distr.wasm`);
    if (!response.ok) throw new Error(`WASM fetch failed: ${response.status}`);
    const { instance } = await WebAssembly.instantiate(await response.arrayBuffer());
    const wasm = instance.exports as DistrExports;

    return {
        calcProbs(faces: number, keep: number, drop = 0, dropHigh = false, modifier: number) {
            for (const n of [faces, keep, drop]) {
                if (!Number.isInteger(n) || n < 0 || n > 0x7fffffff) {
                    throw new RangeError('Dice parameters must be nonnegative i32 integers');
                }
            }
            if (!Number.isInteger(modifier) || modifier < -0x80000000 || modifier > 0x7fffffff) {
                throw new RangeError('Modifier must be a signed i32 integer');
            }

            {
                const status = wasm.alloc_input(3);
                if (!status) throw new Error("Distribution input failed");
            }
            wasm.input_dn(faces);
            wasm.input_repeat_last(keep, drop, dropHigh);
            wasm.input_bias_last(modifier);

            const status = wasm.calc_probs();
            wasm.clear_input();

            if (status !== 0) throw new Error(`Distribution calculation failed (${status})`);
            try {
                const offset = wasm.result_offset();
                const pmf = new Float64Array(
                    wasm.memory.buffer,
                    wasm.pmf_ptr() >>> 0,
                    wasm.result_len() >>> 0,
                ).slice();
                const cdf = new Float64Array(
                    wasm.memory.buffer,
                    wasm.cdf_ptr() >>> 0,
                    wasm.result_len() >>> 0,
                ).slice();
                const ccdf = new Float64Array(
                    wasm.memory.buffer,
                    wasm.ccdf_ptr() >>> 0,
                    wasm.result_len() >>> 0,
                ).slice();
                return { offset, pmf, cdf, ccdf };
            } finally {
                wasm.free_result();
            }
        },
    };
}
