import { LitElement, html, css } from 'lit';
import { customElement, property, state } from 'lit/decorators.js';

@customElement('numeric-stepper')
export class NumericStepper extends LitElement {
    @property() label = '';
    @property({ type: Number }) value = 0;
    @property({ type: Number }) min = -0x7fffffff;
    @property({ type: Number }) max = 0x7fffffff;
    @property({ type: Boolean }) disabled = false;

    @property({ attribute: false })
    values?: readonly number[];

    @property({ attribute: false })
    format: (value: number) => string = String;

    @state() private editing = false;
    @state() private scrubbing = false;

    private holdTimer?: ReturnType<typeof setTimeout>;
    private repeatTimer?: ReturnType<typeof setInterval>;

    private drag?: {
        x: number;
        value: number;
        pointer: number;
    };

    private suppressClick = false;
    private wheelDelta = 0;

    private get lower() {
        return this.values?.[0] ?? this.min;
    }

    private get upper() {
        return this.values?.at(-1) ?? this.max;
    }

    // Value management

    private setValue(value: number) {
        if (this.disabled || !Number.isSafeInteger(value)) return;

        value = Math.max(this.lower, Math.min(this.upper, value));

        if (this.values?.length) {
            value = this.values.reduce((a, b) =>
                Math.abs(a - value) <= Math.abs(b - value) ? a : b
            );
        }

        if (value === this.value) return;

        this.value = value;

        this.dispatchEvent(new CustomEvent<number>('value-change', {
            detail: value,
            bubbles: true,
            composed: true,
        }));
    }

    private step(delta: number, base = this.value) {
        if (this.values?.length) {
            const i = this.values.indexOf(base);
            const j = Math.max(0, Math.min(
                this.values.length - 1, i + delta,
            ));

            this.setValue(this.values[j]);
        } else {
            this.setValue(base + delta);
        }
    }

    // Press and hold

    private startHold(event: PointerEvent, delta: number) {
        if (this.disabled || !event.isPrimary || event.button !== 0) return;

        this.stopHold();

        (event.currentTarget as HTMLElement)
            .setPointerCapture(event.pointerId);

        this.step(delta);

        this.holdTimer = setTimeout(() => {
            this.step(delta);
            this.repeatTimer = setInterval(() => this.step(delta), 75);
        }, 350);
    }

    private stopHold() {
        clearTimeout(this.holdTimer);
        clearInterval(this.repeatTimer);
    }

    // Horizontal scrubbing

    private startDrag(event: PointerEvent) {
        if (this.disabled || !event.isPrimary || event.button !== 0) return;

        this.drag = {
            x: event.clientX,
            value: this.value,
            pointer: event.pointerId,
        };

        this.suppressClick = false;

        (event.currentTarget as HTMLElement)
            .setPointerCapture(event.pointerId);
    }

    private moveDrag(event: PointerEvent) {
        if (this.drag?.pointer !== event.pointerId) return;

        const dx = event.clientX - this.drag.x;

        if (Math.abs(dx) >= 6) {
            this.scrubbing = true;
            this.suppressClick = true;
        }

        if (this.scrubbing) {
            this.step(Math.trunc(dx / 12), this.drag.value);
        }
    }

    private stopDrag(event: PointerEvent) {
        if (this.drag?.pointer !== event.pointerId) return;

        this.drag = undefined;
        this.scrubbing = false;
    }

    // Mouse wheel

    private wheel(event: WheelEvent) {
        if (
            this.disabled ||
            event.ctrlKey ||
            event.metaKey ||
            Math.abs(event.deltaX) > Math.abs(event.deltaY)
        ) return;

        event.preventDefault();

        const scale = event.deltaMode === 1 ? 16
            : event.deltaMode === 2 ? 100
                : 1;

        this.wheelDelta += event.deltaY * scale;

        const delta = Math.trunc(this.wheelDelta / 40);

        if (delta) {
            this.step(-delta);
            this.wheelDelta -= delta * 40;
        }
    }

    // Direct numeric entry

    private async beginEdit() {
        if (this.disabled || this.editing) return;

        this.editing = true;
        await this.updateComplete;

        const input = this.renderRoot.querySelector('input');
        input?.focus();
        input?.select();
    }

    private async finishEdit(commit: boolean, restoreFocus = false) {
        if (!this.editing) return;

        const input = this.renderRoot.querySelector('input');

        this.editing = false;

        if (commit && input) {
            this.setValue(input.valueAsNumber);
        }

        if (restoreFocus) {
            await this.updateComplete;
            this.renderRoot.querySelector<HTMLElement>('.value')?.focus();
        }
    }

    // Keyboard interaction

    private keydown(event: KeyboardEvent) {
        const steps: Record<string, number> = {
            ArrowUp: 1,
            ArrowRight: 1,
            ArrowDown: -1,
            ArrowLeft: -1,
            PageUp: 10,
            PageDown: -10,
        };

        if (event.key in steps) {
            event.preventDefault();
            this.step(steps[event.key]);
        }
    }

    disconnectedCallback() {
        super.disconnectedCallback();
        this.stopHold();
        this.drag = undefined;
        this.scrubbing = false;
    }

    // Rendering

    private renderButton(delta: number) {
        return html`
            <button
                class="step"
                aria-label="${delta < 0 ? 'Decrease' : 'Increase'} ${this.label}"
                ?disabled=${this.disabled}
                @pointerdown=${(e: PointerEvent) => this.startHold(e, delta)}
                @pointerup=${this.stopHold}
                @pointercancel=${this.stopHold}
                @lostpointercapture=${this.stopHold}
                @click=${(e: MouseEvent) => {
                if (e.detail === 0) this.step(delta);
            }}
            >${delta < 0 ? '−' : '+'}</button>
        `;
    }

    private renderValue() {
        if (this.editing) {
            return html`
                <input
                    type="number"
                    inputmode="numeric"
                    aria-label=${this.label}
                    .value=${String(this.value)}
                    min=${this.lower}
                    max=${this.upper}
                    step="1"
                    ?disabled=${this.disabled}
                    @blur=${() => this.finishEdit(true)}
                    @keydown=${(e: KeyboardEvent) => {
                    if (e.key === 'Enter' || e.key === 'Escape') {
                        e.preventDefault();
                        this.finishEdit(e.key === 'Enter', true);
                    }
                }}
                />
            `;
        }

        return html`
            <button
                class="value ${this.scrubbing ? 'scrubbing' : ''}"
                role="spinbutton"
                aria-label=${this.label}
                aria-valuenow=${this.value}
                aria-valuemin=${this.lower}
                aria-valuemax=${this.upper}
                aria-valuetext=${this.format(this.value)}
                ?disabled=${this.disabled}
                @pointerdown=${this.startDrag}
                @pointermove=${this.moveDrag}
                @pointerup=${this.stopDrag}
                @pointercancel=${this.stopDrag}
                @lostpointercapture=${this.stopDrag}
                @wheel=${this.wheel}
                @keydown=${this.keydown}
                @click=${(e: MouseEvent) => {
                if (!this.suppressClick || e.detail === 0) {
                    this.beginEdit();
                }
                this.suppressClick = false;
            }}
            >${this.format(this.value)}</button>
        `;
    }

    render() {
        return html`
            <div class="label">${this.label}</div>
            <div class="stepper">
                ${this.renderButton(-1)}
                ${this.renderValue()}
                ${this.renderButton(1)}
            </div>
        `;
    }

    static styles = css`
        :host {
            display: block;
            min-width: 0;
        }

        .label {
            margin-bottom: 6px;
            text-align: center;
            font-size: 0.875rem;
            color: #555;
        }

        .stepper {
            display: grid;
            grid-template-columns: 44px minmax(0, 1fr) 44px;
            height: 48px;
            border: 1px solid #bbc6cf;
            border-radius: 6px;
            overflow: hidden;
        }

        button, input {
            box-sizing: border-box;
            width: 100%;
            height: 100%;
            min-width: 0;
            margin: 0;
            padding: 0;
            border: 0;
            border-radius: 0;
            background: white;
            color: inherit;
            font: inherit;
            text-align: center;
        }

        button {
            user-select: none;
            -webkit-user-select: none;
            -webkit-touch-callout: none;
        }

        .step {
            font-size: 1.3rem;
            background: #f5f7f9;
            cursor: pointer;
            touch-action: manipulation;
        }

        .step:first-child {
            border-right: 1px solid #dde3e8;
        }

        .step:last-child {
            border-left: 1px solid #dde3e8;
        }

        .step:active, .scrubbing {
            background: #d6e4ef;
        }

        .value, input {
            font-size: 1.125rem;
            font-weight: 600;
            font-variant-numeric: tabular-nums;
        }

        .value {
            cursor: ew-resize;
            touch-action: pan-y;
        }

        input {
            appearance: textfield;
            -moz-appearance: textfield;
        }

        input::-webkit-inner-spin-button,
        input::-webkit-outer-spin-button {
            appearance: none;
            margin: 0;
        }

        :focus-visible {
            outline: 2px solid #557d9e;
            outline-offset: -3px;
        }

        :disabled {
            opacity: 0.5;
            cursor: default;
        }

        @media (hover: hover) {
            .step:hover:not(:disabled) {
                background: #e8eff5;
            }
        }
    `;
}

declare global {
    interface HTMLElementTagNameMap {
        'numeric-stepper': NumericStepper;
    }
}
