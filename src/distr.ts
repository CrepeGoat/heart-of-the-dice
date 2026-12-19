interface DistrExports extends WebAssembly.Exports {
    memory: WebAssembly.Memory;
    calc_probs(faces: number, keep: number, drop: number, dropHigh: boolean): number;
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
        calcProbs(faces: number, keep: number, drop = 0, dropHigh = false) {
            for (const n of [faces, keep, drop]) {
                if (!Number.isInteger(n) || n < 0 || n > 0x7fffffff) {
                    throw new RangeError('Dice parameters must be nonnegative i32 integers');
                }
            }
            const status = wasm.calc_probs(faces, keep, drop, dropHigh);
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
