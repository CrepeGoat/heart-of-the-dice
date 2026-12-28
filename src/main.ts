import './style.css';
import { loadDistributionModule } from './distr';
import coffee from '../assets/bmc-button.png';

import { NumericStepper } from './components/numeric-stepper';

const el = <T extends HTMLElement>(id: string) =>
    document.getElementById(id) as T;

const keep = el<NumericStepper>('keep');
const sides = el<NumericStepper>('sides');
const drop = el<NumericStepper>('drop');
const modifier = el<NumericStepper>('modifier');
const steppers = [sides, keep, drop, modifier];
const controls = el<HTMLFieldSetElement>('controls');
const status = el('status');
const chart = el('chart');
const faces = [2, 4, 6, 8, 10, 12, 20, 100];

sides.values = faces;
sides.format = n => `d${n}`;

modifier.format = n => n > 0 ? `+${n}` : String(n);

el<HTMLImageElement>('coffee').src = coffee;

function drawChart(
    offset: number,
    pmf: Float64Array,
    cdf: Float64Array,
    ccdf: Float64Array,
) {
    // Vertical layout.
    const h = 267;

    const calloutHeight = 40;
    const calloutGap = 8;
    const headingHeight = 30;
    const padding = 8;

    const upperCalloutY = headingHeight + padding;
    const top = upperCalloutY + calloutHeight + calloutGap;
    const bottom = top + h;

    const lowerCalloutY = bottom + calloutGap;

    const height = lowerCalloutY + calloutHeight + padding;

    // Horizontal layout.
    const width = 900;
    const left = 72;
    const right = 20;

    const summaryWidth = 240;
    const summaryGap = 40;
    const w = width - left - right - summaryWidth - summaryGap;
    const summaryLeft = left + w + summaryGap;
    const step = w / pmf.length;

    const svg = document.createElementNS(
        'http://www.w3.org/2000/svg',
        'svg',
    );

    svg.setAttribute('viewBox', `0 0 ${width} ${height}`);
    svg.setAttribute('role', 'group');
    svg.setAttribute(
        'aria-label',
        'Interactive dice outcome stacked probability bar chart',
    );

    function add<K extends keyof SVGElementTagNameMap>(
        tag: K,
        attrs: Record<string, string | number>,
        text?: string,
        parent: Element = svg,
    ): SVGElementTagNameMap[K] {
        const node = document.createElementNS(
            'http://www.w3.org/2000/svg',
            tag,
        );

        for (const [key, value] of Object.entries(attrs)) {
            node.setAttribute(key, String(value));
        }

        if (text !== undefined) {
            node.textContent = text;
        }

        parent.append(node);
        return node;
    }

    // Shared probability grid.
    const count_divs = 2;

    for (let i = 0; i <= count_divs; i++) {
        const y = top + h * (1 - i / count_divs);

        // Main plot gridline.
        add('line', {
            x1: left,
            x2: left + w,
            y1: y,
            y2: y,
            class: 'grid',
        });

        // Summary plot gridline.
        add('line', {
            x1: summaryLeft,
            x2: width - right,
            y1: y,
            y2: y,
            class: 'grid',
        });

        add('text', {
            x: left - 8,
            y: y + 4,
            'text-anchor': 'end',
        }, `${i * (100 / count_divs)}`);
    }

    // Main plot.
    const mainPlot = add('g', { class: 'main-plot' });
    const bars: SVGGElement[] = [];

    const tickEvery = Math.max(1, Math.ceil(pmf.length / 12));

    let hoveredIndex: number | null = null;
    let pinnedIndex: number | null = null;
    let focusedIndex: number | null = null;

    pmf.forEach((p, i) => {
        const x = left + i * step;
        const outcome = offset + i;

        const group = add('g', {
            class: 'outcome-bar',
            role: 'button',
            tabindex: 0,
            'aria-label': `Outcome ${outcome}`,
            'aria-pressed': 'false',
        }, undefined, mainPlot);

        bars.push(group);

        const segments = [
            {
                className: 'bar-cdf',
                prob: cdf[i],
                prob_cum_inv: ccdf[i] + p,
            },
            {
                className: 'bar-pmf',
                prob: p,
                prob_cum_inv: ccdf[i],
            },
            {
                className: 'bar-ccdf',
                prob: ccdf[i],
                prob_cum_inv: 0,
            },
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

        // Outline shown only for the focused outcome.
        add('rect', {
            x: x + step * .1,
            y: top,
            width: step * .8,
            height: h,
            class: 'outcome-outline',
        }, undefined, group);

        // Invisible hitbox covering the entire outcome column.
        add('rect', {
            x,
            y: top,
            width: step,
            height: h,
            class: 'outcome-hitbox',
        }, undefined, group);

        group.addEventListener('pointerenter', (event) => {
            if (event.pointerType === 'touch') return;

            hoveredIndex = i;
            updateFocus();
        });

        group.addEventListener('click', () => {
            togglePin(i);
        });

        group.addEventListener('focus', () => {
            hoveredIndex = i;
            updateFocus();
        });

        group.addEventListener('blur', () => {
            hoveredIndex = null;
            updateFocus();
        });

        group.addEventListener('keydown', (event) => {
            if (event.key === 'Enter' || event.key === ' ') {
                event.preventDefault();
                togglePin(i);
            }
        });

        if (i % tickEvery === 0) {
            add('text', {
                x: x + step / 2,
                y: bottom + 19,
                'text-anchor': 'middle',
            }, String(outcome));
        }
    });

    mainPlot.addEventListener('pointerleave', () => {
        hoveredIndex = null;
        updateFocus();
    });

    // Axis labels.
    add('text', {
        x: left + w / 2,
        y: bottom + 44,
        'text-anchor': 'middle',
    }, 'dice outcome');

    add('text', {
        transform: `translate(15 ${top + h / 2}) rotate(-90)`,
        'text-anchor': 'middle',
    }, '% chance');

    const summary = add('g', { class: 'focus-summary' });

    function togglePin(i: number) {
        pinnedIndex = pinnedIndex === i ? null : i;

        bars.forEach((bar, j) => {
            bar.setAttribute(
                'aria-pressed',
                String(j === pinnedIndex),
            );
        });

        updateFocus();
    }

    function updateFocus() {
        const next = hoveredIndex ?? pinnedIndex;

        if (next === focusedIndex) return;

        if (focusedIndex !== null) {
            bars[focusedIndex].classList.remove('is-focused');
        }

        focusedIndex = next;

        mainPlot.classList.toggle(
            'has-focus',
            focusedIndex !== null,
        );

        if (focusedIndex !== null) {
            bars[focusedIndex].classList.add('is-focused');
        }

        drawSummary(focusedIndex);
    }

    function drawSummary(i: number | null) {
        summary.replaceChildren();

        if (i === null) return;

        const outcome = offset + i;

        const lt = cdf[i];
        const eq = pmf[i];
        const gt = ccdf[i];
        const le = lt + eq;
        const ge = gt + eq;

        const gap = 10;
        const barWidth = (summaryWidth - 2 * gap) / 3;

        const xLeft = summaryLeft;
        const xCenter = xLeft + barWidth + gap;
        const xRight = xCenter + barWidth + gap;

        const minSegmentHeight = 44;

        // Summary heading, in its own reserved row.
        add('text', {
            x: summaryLeft + summaryWidth / 2,
            y: headingHeight / 2 + 5,
            'text-anchor': 'middle',
            class: 'summary-heading',
        }, `Outcome: ${outcome}`, summary);

        function segment(
            x: number,
            prob: number,
            probAbove: number,
            className: string,
        ) {
            add('rect', {
                x,
                y: top + h * probAbove,
                width: barWidth,
                height: h * prob,
                class: className,
            }, undefined, summary);
        }

        function label(
            cx: number,
            cy: number,
            prob: number,
            comparison: string,
        ) {
            add('text', {
                x: cx,
                y: cy - 5,
                'text-anchor': 'middle',
                class: 'summary-label',
            }, comparison, summary);

            add('text', {
                x: cx,
                y: cy + 15,
                'text-anchor': 'middle',
                class: 'summary-percent',
            }, `${(prob * 100).toFixed(1)}%`, summary);
        }

        function callout(
            x: number,
            y: number,
            prob: number,
            probAbove: number,
            comparison: string,
            className: string,
            anchorX: number = x + barWidth / 2,
        ) {
            const cx = x + barWidth / 2;
            const anchorY = top + h * (probAbove + prob / 2);

            const horizontal = anchorX !== cx;

            const endpointX = horizontal
                ? (anchorX > cx ? x + barWidth : x)
                : cx;

            const endpointY = horizontal
                ? y + calloutHeight / 2
                : (y < top ? y + calloutHeight : y);

            // Leader connecting the callout to its segment.
            add('line', {
                x1: anchorX,
                x2: endpointX,
                y1: anchorY,
                y2: endpointY,
                class: 'summary-callout-leader',
            }, undefined, summary);

            // Color-matched callout background.
            add('rect', {
                x,
                y,
                width: barWidth,
                height: calloutHeight,
                rx: 4,
                class: `${className} summary-callout`,
            }, undefined, summary);

            label(
                cx,
                y + calloutHeight / 2 - 2,
                prob,
                comparison,
            );
        }

        function annotation(
            x: number,
            prob: number,
            probAbove: number,
            comparison: string,
            className: string,
            tail: 'upper' | 'lower',
        ) {
            if (h * prob >= minSegmentHeight) {
                // Large segments contain their own labels.
                label(
                    x + barWidth / 2,
                    top + h * (probAbove + prob / 2),
                    prob,
                    comparison,
                );
            } else {
                // Small segments use external callouts.
                callout(
                    x,
                    tail === 'upper'
                        ? upperCalloutY
                        : lowerCalloutY,
                    prob,
                    probAbove,
                    comparison,
                    className,
                );
            }
        }

        // Left: inclusive upper tail only.
        segment(xLeft, ge, 0, 'bar-ccdf');

        // Center: complete focused outcome.
        segment(xCenter, gt, 0, 'bar-ccdf');
        segment(xCenter, eq, gt, 'bar-pmf');
        segment(xCenter, lt, gt + eq, 'bar-cdf');

        // Right: inclusive lower tail only.
        segment(xRight, le, gt, 'bar-cdf');

        // Upper-tail annotations.
        annotation(
            xLeft,
            ge,
            0,
            `≥ ${outcome}`,
            'bar-ccdf',
            'upper',
        );

        annotation(
            xCenter,
            gt,
            0,
            `> ${outcome}`,
            'bar-ccdf',
            'upper',
        );

        // Lower-tail annotations.
        annotation(
            xCenter,
            lt,
            gt + eq,
            `< ${outcome}`,
            'bar-cdf',
            'lower',
        );

        annotation(
            xRight,
            le,
            gt,
            `≤ ${outcome}`,
            'bar-cdf',
            'lower',
        );

        if (h * eq >= minSegmentHeight) {
            // Large PMF: annotate directly inside the segment.
            label(
                xCenter + barWidth / 2,
                top + h * (gt + eq / 2),
                eq,
                `= ${outcome}`,
            );
        } else {
            // Small PMF: use the larger outer whitespace region.
            const useLeft = lt >= gt;

            const whitespaceHeight = h * (useLeft ? lt : gt);
            const whitespaceTop = useLeft
                ? top + h * ge
                : top;

            const calloutX = useLeft ? xLeft : xRight;
            const calloutY = whitespaceTop
                + (whitespaceHeight - calloutHeight) / 2;

            // Anchor at the corresponding edge of the PMF segment.
            const anchorX = useLeft
                ? xCenter
                : xCenter + barWidth;

            callout(
                calloutX,
                calloutY,
                eq,
                gt,
                `= ${outcome}`,
                'bar-pmf',
                anchorX,
            );
        }
    }

    chart.replaceChildren(svg);
}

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
            );

            drawChart(offset + b, pmf, cdf, ccdf);

            status.textContent = '';
        } catch (error) {
            chart.replaceChildren();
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
