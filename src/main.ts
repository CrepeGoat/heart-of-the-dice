import './style.css';

import {
    loadDistributionModule,
    compileConfiguration,
} from './distr';

import { formatConfiguration } from './configuration';

import coffee from '../assets/bmc-button.png';

import './components/dice-configuration';
import './components/distribution-chart';

import type { DiceConfiguration } from './components/dice-configuration';
import type { DistributionChart } from './components/distribution-chart';

const el = <T extends HTMLElement>(id: string) =>
    document.getElementById(id) as T;

const controls = el<DiceConfiguration>('controls');
const chart = el<DistributionChart>('chart');
const status = el('status');
const diceLabel = el('dice-label');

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
        try {
            const config = controls.value;
            const program = compileConfiguration(config);

            const { offset, pmf, cdf, ccdf } =
                distr.calcProbs(program);

            chart.offset = offset;
            chart.pmf = pmf;
            chart.cdf = cdf;
            chart.ccdf = ccdf;

            diceLabel.textContent =
                formatConfiguration(config);

            status.textContent = '';
        } catch (error) {
            chart.pmf = new Float64Array();
            chart.cdf = new Float64Array();
            chart.ccdf = new Float64Array();

            diceLabel.textContent = '';
            status.textContent = String(error);
        }
    }

    function preset(faces: number, keep: number, drop: number) {
        controls.value = {
            groups: [{ faces, keep, drop }],
            modifier: 0,
        };

        scheduleUpdate();
    }

    el('flat').onclick = () => preset(20, 1, 0);
    el('advantage').onclick = () => preset(20, 1, -1);
    el('disadvantage').onclick = () => preset(20, 1, 1);
    el('stat').onclick = () => preset(6, 3, -1);

    controls.addEventListener(
        'configuration-change',
        scheduleUpdate,
    );

    controls.disabled = false;

    update();
}

init().catch(error => {
    status.textContent = String(error);
});
