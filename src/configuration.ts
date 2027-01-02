export interface DiceGroup {
    faces: number;
    keep: number;
    drop: number;
}

export interface DiceConfiguration {
    groups: DiceGroup[];
    modifier: number;
}

export const faces = [2, 4, 6, 8, 10, 12, 20, 100];

export function formatConfiguration(config: DiceConfiguration): string {
    const terms = config.groups.map(({ faces, keep, drop }) => {
        let term = `${keep + Math.abs(drop)}d${faces}`;

        if (drop !== 0) {
            term += ` keep ${drop < 0 ? 'highest' : 'lowest'} ${keep}`;
        }

        return term;
    });

    let expression = terms.join(' + ');

    if (config.modifier !== 0) {
        expression += config.modifier < 0
            ? ` - ${Math.abs(config.modifier)}`
            : ` + ${config.modifier}`;
    }

    return expression;
}
