import './style.css';
import { loadDistributionModule } from './distr';
import coffee from '../assets/bmc-button.png';

import { NumericStepper } from './components/numeric-stepper';
import './components/distribution-chart';
import type { DistributionChart } from './components/distribution-chart';

const el = <T extends HTMLElement>(id: string) =>
    document.getElementById(id) as T;

const keep = el<NumericStepper>('keep');
const sides = el<NumericStepper>('sides');
const drop = el<NumericStepper>('drop');
const modifier = el<NumericStepper>('modifier');
const steppers = [sides, keep, drop, modifier];
const controls = el<HTMLFieldSetElement>('controls');
const status = el('status');
const chart = el<DistributionChart>('chart');
const faces = [2, 4, 6, 8, 10, 12, 20, 100];

sides.values = faces;
sides.format = n => `d${n}`;

modifier.format = n => n > 0 ? `+${n}` : String(n);

el<HTMLImageElement>('coffee').src = coffee;

async function init() {
    const distr = await loadDistributionModule();

    let pendingFrame: number | null = null;

    function scheduleUpdate() {
        if (pendingFrame !== null) return;

        pendingFrame = requestAnimationFrame(() => {
            pendingFrame = null;
            update();
        });
    }

    function update() {
        const s = sides.value;
        const k = keep.value;
        const d = drop.value;
        const b = modifier.value;

        try {
            if (
                ![s, k, d, b].every(Number.isSafeInteger)
                || k < 0
                || !faces.includes(s)
            ) {
                throw new Error('Enter valid integer parameters.');
            }

            let label = `${k + Math.abs(d)}d${s}`;

            if (d !== 0) {
                label += ` keep ${d < 0 ? 'highest' : 'lowest'} ${k}`;
            }

            if (b !== 0) {
                label = `${d !== 0 ? `(${label})` : label} ${b < 0 ? '-' : '+'} ${Math.abs(b)}`;
            }

            el('dice-label').textContent = `-> ${label}`;

            const { offset, pmf, cdf, ccdf } = distr.calcProbs(
                s,
                k,
                Math.abs(d),
                d > 0,
                b
            );

            chart.offset = offset;
            chart.pmf = pmf;
            chart.cdf = cdf;
            chart.ccdf = ccdf;

            status.textContent = '';
        } catch (error) {
            chart.pmf = new Float64Array();
            chart.cdf = new Float64Array();
            chart.ccdf = new Float64Array();

            el('dice-label').textContent = '';
            status.textContent = String(error);
        }
    }

    function preset(s: number, k: number, d: number) {
        sides.value = s;
        keep.value = k;
        drop.value = d;
        modifier.value = 0;

        scheduleUpdate();
    }

    el('flat').onclick = () => preset(20, 1, 0);
    el('advantage').onclick = () => preset(20, 1, -1);
    el('disadvantage').onclick = () => preset(20, 1, 1);
    el('stat').onclick = () => preset(6, 3, -1);

    controls.addEventListener('value-change', scheduleUpdate);

    controls.disabled = false;

    for (const stepper of steppers) {
        stepper.disabled = false;
    }

    update();
}

init().catch(error => {
    status.textContent = String(error);
});
