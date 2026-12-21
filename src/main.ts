import './style.css';
import { loadDistributionModule } from './distr';
import coffee from '../assets/bmc-button.png';

const el = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const keep = el<HTMLInputElement>('keep');
const sides = el<HTMLInputElement>('sides');
const drop = el<HTMLInputElement>('drop');
const modifier = el<HTMLInputElement>('modifier');
const controls = el<HTMLFieldSetElement>('controls');
const status = el('status');
const chart = el('chart');
const faces = [2, 4, 6, 8, 10, 12, 20, 100];
el<HTMLImageElement>('coffee').src = coffee;

function drawChart(
    offset: number,
    pmf: Float64Array,
    cdf: Float64Array,
    ccdf: Float64Array,
) {
    const width = 900, height = 360, left = 72, top = 20;
    const w = width - left - 20, h = height - top - 65;
    const step = w / pmf.length;

    const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
    svg.setAttribute('viewBox', `0 0 ${width} ${height}`);
    svg.setAttribute('role', 'img');
    svg.setAttribute('aria-label', 'Dice outcome stacked probability bar chart');

    function add(
        tag: string,
        attrs: Record<string, string | number>,
        text?: string,
        parent: Element = svg,
    ) {
        const node = document.createElementNS(svg.namespaceURI, tag);
        for (const [key, value] of Object.entries(attrs))
            node.setAttribute(key, String(value));
        if (text !== undefined) node.textContent = text;
        parent.append(node);
        return node;
    }

    const count_divs = 2
    for (let i = 0; i <= count_divs; i++) {
        const y = top + h * (1 - i / count_divs);
        add('line', {
            x1: left, x2: left + w,
            y1: y, y2: y,
            class: 'grid',
        });
        add('text', {
            x: left - 8, y: y + 4,
            'text-anchor': 'end',
        }, `${i * (100 / count_divs)}`);
    }

    const tickEvery = Math.max(1, Math.ceil(pmf.length / 12));

    pmf.forEach((p, i) => {
        const x = left + i * step;
        const outcome = offset + i;
        const group = add('g', {});

        const segments = [
            { className: "bar-cdf", prob: cdf[i], prob_cum_inv: ccdf[i] + p },
            { className: "bar-pmf", prob: p, prob_cum_inv: ccdf[i] },
            { className: "bar-ccdf", prob: ccdf[i], prob_cum_inv: 0 },
        ];

        for (const { prob, prob_cum_inv, className } of segments) {
            add('rect', {
                x: x + step * .1,
                y: top + h * prob_cum_inv,
                width: step * .8,
                height: h * prob,
                class: className,
            }, undefined, group);
        }

        add('title', {}, [
            `Outcome: ${outcome}`,
            `Pr(roll > ${outcome}): ${(ccdf[i] * 100).toFixed(1)}%`,
            `Pr(roll = ${outcome}): ${(p * 100).toFixed(1)}%`,
            `Pr(roll < ${outcome}): ${(cdf[i] * 100).toFixed(1)}%`,
        ].join('\n'), group);

        if (i % tickEvery === 0) {
            add('text', {
                x: x + step / 2,
                y: top + h + 19,
                'text-anchor': 'middle',
            }, String(outcome));
        }
    });

    add('text', {
        x: left + w / 2,
        y: height - 12,
        'text-anchor': 'middle',
    }, 'dice outcome');

    add('text', {
        transform: `translate(15 ${top + h / 2}) rotate(-90)`,
        'text-anchor': 'middle',
    }, '% chance');

    chart.replaceChildren(svg);
}

async function init() {
    const distr = await loadDistributionModule();
    function update() {
        const s = faces[sides.valueAsNumber], k = keep.valueAsNumber, d = drop.valueAsNumber, b = modifier.valueAsNumber;
        el('sides-value').textContent = 'd' + String(s);
        try {
            if (![s, k, d, b].every(Number.isSafeInteger) || k < 0) {
                throw new Error('Enter valid integer parameters.');
            }
            let label = `${k + Math.abs(d)}d${s}`;
            if (d !== 0) label += ` keep ${d < 0 ? 'highest' : 'lowest'} ${k}`;
            if (b !== 0) label = `${d !== 0 ? `(${label})` : label} ${b < 0 ? '-' : '+'} ${Math.abs(b)}`;
            el('dice-label').textContent = `-> ${label}`;
            const { offset, pmf, cdf, ccdf } = distr.calcProbs(s, k, Math.abs(d), d > 0);
            drawChart(offset + b, pmf, cdf, ccdf);
            status.textContent = '';
        } catch (error) {
            chart.replaceChildren();
            el('dice-label').textContent = '';
            status.textContent = String(error);
        }
    }
    function preset(s: number, k: number, d: number) {
        keep.value = String(k);
        sides.value = String(faces.indexOf(s));
        drop.value = String(d);
        modifier.value = '0';
        update();
    }
    el('flat').onclick = () => preset(20, 1, 0);
    el('advantage').onclick = () => preset(20, 1, - 1);
    el('disadvantage').onclick = () => preset(20, 1, 1);
    el('stat').onclick = () => preset(6, 3, -1);
    controls.addEventListener('input', update);
    controls.disabled = false;
    update();
}
init().catch(error => { status.textContent = String(error); });
