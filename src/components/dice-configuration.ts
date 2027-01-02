/*
slop notes:

This component owns the collection of dice groups and renders the existing numeric steppers.

I'm not introducing a separate <dice-group> component yet, since each row is simple enough to implement as a template method.

One important detail here is Lit's repeat() directive. It preserves the identity of individual dice group DOM elements when other groups are removed. This is particularly useful for your steppers, which maintain internal gesture and editing state.
*/

import { LitElement, html, css } from 'lit';
import { customElement, property } from 'lit/decorators.js';
import { repeat } from 'lit/directives/repeat.js';

import './numeric-stepper';

import {
    faces,
    type DiceGroup,
    type DiceConfiguration as Configuration,
} from '../configuration';

@customElement('dice-configuration')
export class DiceConfiguration extends LitElement {
    @property({ attribute: false })
    value: Configuration = {
        groups: [{ faces: 20, keep: 1, drop: 0 }],
        modifier: 0,
    };

    @property({ type: Boolean })
    disabled = false;

    private readonly groupIds = new WeakMap<DiceGroup, number>();
    private nextId = 0;

    private groupId(group: DiceGroup) {
        let id = this.groupIds.get(group);

        if (id === undefined) {
            id = this.nextId++;
            this.groupIds.set(group, id);
        }

        return id;
    }

    private setValue(value: Configuration) {
        if (this.disabled) return;

        this.value = value;

        this.dispatchEvent(new CustomEvent<Configuration>(
            'configuration-change',
            {
                detail: value,
                bubbles: true,
                composed: true,
            },
        ));
    }

    private updateGroup(
        index: number,
        key: keyof DiceGroup,
        value: number,
    ) {
        const groups = [...this.value.groups];

        const previous = groups[index];
        const next = { ...previous, [key]: value };

        // Preserve component identity when editing a group.
        this.groupIds.set(next, this.groupId(previous));

        groups[index] = next;

        this.setValue({ ...this.value, groups });
    }

    private addGroup() {
        this.setValue({
            ...this.value,
            groups: [
                ...this.value.groups,
                { faces: 6, keep: 1, drop: 0 },
            ],
        });
    }

    private removeGroup(index: number) {
        if (this.value.groups.length <= 1) return;

        this.setValue({
            ...this.value,
            groups: this.value.groups.filter(
                (_, i) => i !== index,
            ),
        });
    }

    private updateModifier(event: CustomEvent<number>) {
        this.setValue({
            ...this.value,
            modifier: event.detail,
        });
    }

    private renderGroup(group: DiceGroup, index: number) {
        return html`
            <div class="dice-group">
                <numeric-stepper
                    label="Die type"
                    .value=${group.faces}
                    .values=${faces}
                    .format=${(n: number) => `d${n}`}
                    .disabled=${this.disabled}
                    @value-change=${(e: CustomEvent<number>) =>
                this.updateGroup(index, 'faces', e.detail)}
                ></numeric-stepper>

                <numeric-stepper
                    label="# kept"
                    min="0"
                    .value=${group.keep}
                    .disabled=${this.disabled}
                    @value-change=${(e: CustomEvent<number>) =>
                this.updateGroup(index, 'keep', e.detail)}
                ></numeric-stepper>

                <numeric-stepper
                    label="# dropped"
                    .value=${group.drop}
                    .disabled=${this.disabled}
                    @value-change=${(e: CustomEvent<number>) =>
                this.updateGroup(index, 'drop', e.detail)}
                ></numeric-stepper>

                <button
                    class="remove"
                    type="button"
                    aria-label="Remove dice group ${index + 1}"
                    ?disabled=${this.disabled ||
            this.value.groups.length === 1}
                    @click=${() => this.removeGroup(index)}
                >×</button>
            </div>
        `;
    }

    render() {
        return html`
            <div class="groups">
                ${repeat(
            this.value.groups,
            group => this.groupId(group),
            (group, index) => this.renderGroup(group, index),
        )}
            </div>

            <div class="actions">
                <button
                    type="button"
                    ?disabled=${this.disabled}
                    @click=${this.addGroup}
                >+ Add dice</button>

                <numeric-stepper
                    class="modifier"
                    label="Modifier"
                    .value=${this.value.modifier}
                    .format=${(n: number) =>
                n > 0 ? `+${n}` : String(n)}
                    .disabled=${this.disabled}
                    @value-change=${this.updateModifier}
                ></numeric-stepper>
            </div>
        `;
    }

    static styles = css`
        :host {
            display: block;
            max-width: 800px;
            min-width: 0;
        }

        .groups {
            display: grid;
            gap: 12px;
        }

        .dice-group {
            display: grid;
            grid-template-columns:
                repeat(3, minmax(0, 1fr)) 44px;
            gap: 12px;
            align-items: end;
        }

        .actions {
            display: flex;
            align-items: end;
            justify-content: space-between;
            gap: 12px;
            margin-top: 16px;
        }

        .modifier {
            width: 180px;
            max-width: 55%;
        }

        .chart-container {
            width: 100%;
        }

        .outcome-selector {
            box-sizing: border-box;
            margin-bottom: 8px;
        }

        .outcome-selector numeric-stepper {
            max-width: 180px;
            margin-inline: auto;
        }

        button {
            box-sizing: border-box;
            min-height: 44px;
            padding: 8px 14px;
            border: 1px solid #bbc6cf;
            border-radius: 6px;
            background: white;
            color: #315b7c;
            font: inherit;
            cursor: pointer;
            touch-action: manipulation;
        }

        .remove {
            height: 50px;
            padding: 0;
            font-size: 1.5rem;
        }

        button:disabled {
            opacity: 0.35;
            cursor: default;
        }

        button:focus-visible {
            outline: 2px solid #557d9e;
            outline-offset: 2px;
        }

        @media (hover: hover) {
            button:hover:not(:disabled) {
                background: #edf5fa;
            }
        }

        @media (max-width: 650px) {
            .outcome-selector {
                margin-left: auto !important;
                margin-right: 0;
                width: min(100%, 180px) !important;
            }
        }
    `;
}

declare global {
    interface HTMLElementTagNameMap {
        'dice-configuration': DiceConfiguration;
    }
}
