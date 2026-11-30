import { empty } from "./factories";

async function testUniformAsync(min: number, max: number) {
    const x = empty([128, 130]);
    x.uniform_(min, max);
    const a = (await x.toArrayAsync()) as number[][];
    let sum = 0.0;
    let squaredDeviationSum = 0.0;
    let count = 0;
    for (const row of a) {
        for (const value of row) {
            expect(value).toBeGreaterThanOrEqual(min);
            expect(value).toBeLessThanOrEqual(max);
            const normalized = (value - min) / (max - min);
            sum += normalized;
            squaredDeviationSum += (normalized - 0.5) ** 2;
            count++;
        }
    }
    // Hoeffding bounds: at most 1e-12 false failures per moment for independent
    // uniform samples. Normalization gives every interval the same sensitivity.
    const tolerance = Math.sqrt(Math.log(2 / 1e-12) / (2 * count));
    expect(Math.abs(sum / count - 0.5)).toBeLessThanOrEqual(tolerance);
    expect(Math.abs(squaredDeviationSum / count - 1 / 12)).toBeLessThanOrEqual(
        tolerance / 4
    );
}

test("uniform_ -1 to 1", async () => {
    await testUniformAsync(-1, 1);
});

test("uniform_ 5 to 11", async () => {
    await testUniformAsync(5, 11);
});

test("uniform_ -0.6 to -0.4", async () => {
    await testUniformAsync(-0.6, -0.4);
});

test("two uniforms are not the same", async () => {
    const x = empty([11]);
    x.uniform_(-1, 1);
    const y = empty([11]);
    y.uniform_(-1, 1);
    const a = (await x.toArrayAsync()) as number[];
    const b = (await y.toArrayAsync()) as number[];
    let same = true;
    for (let i = 0; i < 11; i++) {
        if (a[i] !== b[i]) {
            same = false;
            break;
        }
    }
    expect(same).toBe(false);
});
