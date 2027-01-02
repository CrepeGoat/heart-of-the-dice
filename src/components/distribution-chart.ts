import { LitElement, html, svg, css, nothing } from 'lit';
import { customElement, property, state } from 'lit/decorators.js';
import type { PropertyValues } from 'lit';
import './numeric-stepper';

@customElement('distribution-chart')
export class DistributionChart extends LitElement {
    @property({ type: Number }) offset = 0;
    @property({ attribute: false }) pmf = new Float64Array();
    @property({ attribute: false }) cdf = new Float64Array();
    @property({ attribute: false }) ccdf = new Float64Array();

    @state() private hoveredIndex: number | null = null;
    @state() private pinnedIndex: number | null = null;

    private get focusedIndex() {
        return this.hoveredIndex ?? this.pinnedIndex;
    }

    // Vertical layout

    private readonly h = 267;
    private readonly calloutHeight = 40;
    private readonly calloutGap = 8;
    private readonly headingHeight = 0;
    private readonly padding = 8;

    private get upperCalloutY() {
        return this.headingHeight + this.padding;
    }

    private get top() {
        return this.upperCalloutY
            + this.calloutHeight
            + this.calloutGap;
    }

    private get bottom() {
        return this.top + this.h;
    }

    private get lowerCalloutY() {
        return this.bottom + this.calloutGap;
    }

    private get height() {
        return this.lowerCalloutY
            + this.calloutHeight
            + this.padding;
    }

    // Horizontal layout

    private readonly width = 900;
    private readonly left = 72;
    private readonly right = 20;
    private readonly summaryWidth = 240;
    private readonly summaryGap = 40;

    private get w() {
        return this.width
            - this.left
            - this.right
            - this.summaryWidth
            - this.summaryGap;
    }

    private get summaryLeft() {
        return this.left + this.w + this.summaryGap;
    }

    private get step() {
        return this.w / this.pmf.length;
    }

    // Interaction

    private togglePin(i: number) {
        this.pinnedIndex = this.pinnedIndex === i ? null : i;
    }

    private hover(i: number, event: PointerEvent) {
        if (event.pointerType !== 'touch') {
            this.hoveredIndex = i;
        }
    }

    private clearHover() {
        this.hoveredIndex = null;
    }

    private keydown(i: number, event: KeyboardEvent) {
        if (event.key === 'Enter' || event.key === ' ') {
            event.preventDefault();
            this.togglePin(i);
        }
    }

    protected willUpdate(changed: PropertyValues) {
        // Reset selection when the distribution changes,
        // matching the original drawChart behavior.
        if (
            changed.has('offset') ||
            changed.has('pmf') ||
            changed.has('cdf') ||
            changed.has('ccdf')
        ) {
            this.hoveredIndex = null;
            this.pinnedIndex = null;
        }
    }

    // Shared SVG primitives

    private segment(
        x: number,
        width: number,
        prob: number,
        probAbove: number,
        className: string,
    ) {
        return svg`
            <rect
                x=${x}
                y=${this.top + this.h * probAbove}
                width=${width}
                height=${this.h * prob}
                class=${className}
            />
        `;
    }

    // Probability grid

    private renderGrid() {
        return [0, 0.5, 1].map(p => {
            const y = this.top + this.h * (1 - p);

            return svg`
                <line
                    x1=${this.left}
                    x2=${this.left + this.w}
                    y1=${y}
                    y2=${y}
                    class="grid"
                />
                <line
                    x1=${this.summaryLeft}
                    x2=${this.width - this.right}
                    y1=${y}
                    y2=${y}
                    class="grid"
                />
                <text
                    x=${this.left - 8}
                    y=${y + 4}
                    text-anchor="end"
                >${p * 100}</text>
            `;
        });
    }

    // Main distribution plot

    private renderBar(i: number) {
        const x = this.left + i * this.step;
        const barX = x + this.step * 0.1;
        const barWidth = this.step * 0.8;

        const p = this.pmf[i];
        const lt = this.cdf[i];
        const gt = this.ccdf[i];

        const focused = i === this.focusedIndex;

        return svg`
            <g
                class="outcome-bar ${focused ? 'is-focused' : ''}"
                role="button"
                tabindex="0"
                aria-label="Outcome ${this.offset + i}"
                aria-pressed=${String(i === this.pinnedIndex)}
                @pointerenter=${(e: PointerEvent) => this.hover(i, e)}
                @click=${() => this.togglePin(i)}
                @focus=${() => this.hoveredIndex = i}
                @blur=${this.clearHover}
                @keydown=${(e: KeyboardEvent) => this.keydown(i, e)}
            >
                ${this.segment(
            barX, barWidth, lt, gt + p, 'bar-cdf',
        )}

                ${this.segment(
            barX, barWidth, p, gt, 'bar-pmf',
        )}

                ${this.segment(
            barX, barWidth, gt, 0, 'bar-ccdf',
        )}

                <rect
                    x=${barX}
                    y=${this.top}
                    width=${barWidth}
                    height=${this.h}
                    class="outcome-outline"
                />

                <rect
                    x=${x}
                    y=${this.top}
                    width=${this.step}
                    height=${this.h}
                    class="outcome-hitbox"
                />
            </g>
        `;
    }

    private renderMainPlot() {
        return svg`
            <g
                class="main-plot ${this.focusedIndex !== null ? 'has-focus' : ''
            }"
                @pointerleave=${this.clearHover}
            >
                ${Array.from(
                this.pmf,
                (_, i) => this.renderBar(i),
            )}
            </g>
        `;
    }

    private renderAxes() {
        const tickEvery = Math.max(
            1,
            Math.ceil(this.pmf.length / 12),
        );

        return svg`
            ${Array.from(this.pmf, (_, i) =>
            i % tickEvery === 0
                ? svg`
                        <text
                            x=${this.left + (i + 0.5) * this.step}
                            y=${this.bottom + 19}
                            text-anchor="middle"
                        >${this.offset + i}</text>
                    `
                : nothing
        )}

            <text
                x=${this.left + this.w / 2}
                y=${this.bottom + 44}
                text-anchor="middle"
            >dice outcome</text>

            <text
                transform="translate(
                    15 ${this.top + this.h / 2}
                ) rotate(-90)"
                text-anchor="middle"
            >% chance</text>
        `;
    }

    // Focus summary primitives

    private readonly summaryBarGap = 10;
    private readonly minSegmentHeight = 44;

    private get summaryBarWidth() {
        return (this.summaryWidth - 2 * this.summaryBarGap) / 3;
    }

    private label(
        cx: number,
        cy: number,
        prob: number,
        comparison: string,
    ) {
        return svg`
            <text
                x=${cx}
                y=${cy - 5}
                text-anchor="middle"
                class="summary-label"
            >${comparison}</text>

            <text
                x=${cx}
                y=${cy + 15}
                text-anchor="middle"
                class="summary-percent"
            >${(prob * 100).toFixed(1)}%</text>
        `;
    }

    private callout(
        x: number,
        y: number,
        prob: number,
        probAbove: number,
        comparison: string,
        className: string,
        anchorX = x + this.summaryBarWidth / 2,
    ) {
        const barWidth = this.summaryBarWidth;
        const cx = x + barWidth / 2;

        const anchorY = this.top
            + this.h * (probAbove + prob / 2);

        const horizontal = anchorX !== cx;

        const endpointX = horizontal
            ? (anchorX > cx ? x + barWidth : x)
            : cx;

        const endpointY = horizontal
            ? y + this.calloutHeight / 2
            : (y < this.top ? y + this.calloutHeight : y);

        return svg`
            <line
                x1=${anchorX}
                x2=${endpointX}
                y1=${anchorY}
                y2=${endpointY}
                class="summary-callout-leader"
            />

            <rect
                x=${x}
                y=${y}
                width=${barWidth}
                height=${this.calloutHeight}
                rx="4"
                class="${className} summary-callout"
            />

            ${this.label(
            cx,
            y + this.calloutHeight / 2 - 2,
            prob,
            comparison,
        )}
        `;
    }

    private annotation(
        x: number,
        prob: number,
        probAbove: number,
        comparison: string,
        className: string,
        tail: 'upper' | 'lower',
    ) {
        if (this.h * prob >= this.minSegmentHeight) {
            return this.label(
                x + this.summaryBarWidth / 2,
                this.top + this.h * (probAbove + prob / 2),
                prob,
                comparison,
            );
        }

        return this.callout(
            x,
            tail === 'upper'
                ? this.upperCalloutY
                : this.lowerCalloutY,
            prob,
            probAbove,
            comparison,
            className,
        );
    }

    // PMF annotation

    private renderPmfAnnotation(
        outcome: number,
        lt: number,
        eq: number,
        gt: number,
        xLeft: number,
        xCenter: number,
        xRight: number,
    ) {
        const barWidth = this.summaryBarWidth;

        if (this.h * eq >= this.minSegmentHeight) {
            return this.label(
                xCenter + barWidth / 2,
                this.top + this.h * (gt + eq / 2),
                eq,
                `= ${outcome}`,
            );
        }

        // Use whichever outer column has more whitespace.
        const useLeft = lt >= gt;

        const whitespaceHeight = this.h * (useLeft ? lt : gt);

        const whitespaceTop = useLeft
            ? this.top + this.h * (gt + eq)
            : this.top;

        return this.callout(
            useLeft ? xLeft : xRight,
            whitespaceTop
            + (whitespaceHeight - this.calloutHeight) / 2,
            eq,
            gt,
            `= ${outcome}`,
            'bar-pmf',
            useLeft ? xCenter : xCenter + barWidth,
        );
    }

    private selectOutcome(event: CustomEvent<number>) {
        const i = event.detail - this.offset;

        if (i < 0 || i >= this.pmf.length) return;

        this.hoveredIndex = null;
        this.pinnedIndex = i;
    }

    // Focus summary

    private renderSummary() {
        const i = this.focusedIndex;

        if (i === null || i >= this.pmf.length) {
            return nothing;
        }

        const outcome = this.offset + i;

        const lt = this.cdf[i];
        const eq = this.pmf[i];
        const gt = this.ccdf[i];

        const le = lt + eq;
        const ge = gt + eq;

        const barWidth = this.summaryBarWidth;

        const xLeft = this.summaryLeft;
        const xCenter = xLeft + barWidth + this.summaryBarGap;
        const xRight = xCenter + barWidth + this.summaryBarGap;

        return svg`
            <g class="focus-summary">
                <!-- Left: inclusive upper tail -->

                ${this.segment(
            xLeft, barWidth, ge, 0, 'bar-ccdf',
        )}

                <!-- Center: complete focused outcome -->

                ${this.segment(
            xCenter, barWidth, gt, 0, 'bar-ccdf',
        )}

                ${this.segment(
            xCenter, barWidth, eq, gt, 'bar-pmf',
        )}

                ${this.segment(
            xCenter, barWidth, lt, gt + eq, 'bar-cdf',
        )}

                <!-- Right: inclusive lower tail -->

                ${this.segment(
            xRight, barWidth, le, gt, 'bar-cdf',
        )}

                <!-- Upper-tail annotations -->

                ${this.annotation(
            xLeft, ge, 0,
            `≥ ${outcome}`, 'bar-ccdf', 'upper',
        )}

                ${this.annotation(
            xCenter, gt, 0,
            `> ${outcome}`, 'bar-ccdf', 'upper',
        )}

                <!-- Lower-tail annotations -->

                ${this.annotation(
            xCenter, lt, gt + eq,
            `< ${outcome}`, 'bar-cdf', 'lower',
        )}

                ${this.annotation(
            xRight, le, gt,
            `≤ ${outcome}`, 'bar-cdf', 'lower',
        )}

                ${this.renderPmfAnnotation(
            outcome, lt, eq, gt,
            xLeft, xCenter, xRight,
        )}
            </g>
        `;
    }

    // Root template

    render() {
        if (
            this.pmf.length === 0 ||
            this.pmf.length !== this.cdf.length ||
            this.pmf.length !== this.ccdf.length
        ) {
            return nothing;
        }

        const outcome = this.offset + (this.focusedIndex ?? 0);

        return html`
        <div class="chart-container">
            <div
                class="outcome-selector"
                style="
                    margin-left: ${100 * this.summaryLeft / this.width}%;
                    width: ${100 * this.summaryWidth / this.width}%;
                "
            >
                <numeric-stepper
                    label="Outcome"
                    .value=${outcome}
                    .min=${this.offset}
                    .max=${this.offset + this.pmf.length - 1}
                    @value-change=${this.selectOutcome}
                ></numeric-stepper>
            </div>

            <svg
                viewBox="0 0 ${this.width} ${this.height}"
                role="group"
                aria-label="Interactive dice outcome stacked probability bar chart"
            >
                ${this.renderGrid()}
                ${this.renderMainPlot()}
                ${this.renderAxes()}
                ${this.renderSummary()}
            </svg>
        </div>
    `;
    }

    static styles = css`
        :host {
            display: block;
            min-width: 0;
        }

        svg {
            width: 100%;
            display: block;
            font-size: 12px;
            fill: var(--color-chart-text, #333);
        }

        .grid {
            stroke: var(--color-grid, #ddd);
        }

        .bar-cdf {
            fill: var(--color-cdf, #AEEFFC);
        }

        .bar-pmf {
            fill: var(--color-pmf, #B2FCAE);
        }

        .bar-ccdf {
            fill: var(--color-ccdf, #FBFCAE);
        }

        /* Interactive outcome bars */

        .outcome-bar {
            cursor: pointer;
            transition: opacity 100ms ease;
        }

        .main-plot.has-focus .outcome-bar:not(.is-focused) {
            opacity: var(--unfocused-opacity, 0.65);
        }

        .outcome-outline {
            fill: none;
            stroke: var(--color-focus-outline, #111);
            stroke-width: 2;
            vector-effect: non-scaling-stroke;
            opacity: 0;
            pointer-events: none;
        }

        .outcome-bar.is-focused .outcome-outline {
            opacity: 1;
        }

        .outcome-hitbox {
            fill: transparent;
            pointer-events: all;
        }

        .outcome-bar:focus-visible .outcome-outline {
            opacity: 1;
            stroke-dasharray: 3 2;
        }

        /* Focus summary */

        .focus-summary {
            pointer-events: none;
        }

        .summary-heading {
            font-size: 15px;
            font-weight: 600;
        }

        .summary-label {
            font-size: 13px;
            font-weight: 500;
        }

        .summary-percent {
            font-size: 19px;
            font-weight: 700;
            font-variant-numeric: tabular-nums;
        }

        .summary-callout {
            stroke: #333;
            stroke-opacity: 0.2;
            stroke-width: 1;
        }

        .summary-callout-leader {
            stroke: var(--color-chart-text, #333);
            stroke-opacity: 0.5;
            stroke-width: 1;
            stroke-dasharray: 3 3;
            pointer-events: none;
        }

        @media (prefers-reduced-motion: reduce) {
            .outcome-bar {
                transition: none;
            }
        }
    `;
}

declare global {
    interface HTMLElementTagNameMap {
        'distribution-chart': DistributionChart;
    }
}
