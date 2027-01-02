export interface DiceGroup {
    faces: number;
    keep: number;
    drop: number;
}

export interface DiceConfiguration {
    groups: DiceGroup[];
}

export const faces = [1, 2, 4, 6, 8, 10, 12, 20, 100];

export function formatConfiguration(
    config: DiceConfiguration,
): string {
    return config.groups.map(({ faces, keep, drop }, i) => {
        if (faces === 1) {
            const sign = keep < 0
                ? (i === 0 ? '-' : ' - ')
                : (i === 0 ? '' : ' + ');

            return sign + Math.abs(keep);
        }

        let term = `${keep + Math.abs(drop)}d${faces}`;

        if (drop !== 0) {
            term += ` keep ${drop < 0 ? 'highest' : 'lowest'} ${keep}`;
        }

        return (i === 0 ? '' : ' + ') + term;
    }).join('');
}
