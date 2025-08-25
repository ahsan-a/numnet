export const lRelu = (x: number) => (x < 0 ? x * 0.01 : x);
export const dlRelu = (x: number) => (x < 0 ? 0.01 : 1);
export function heInit(fanIn: number): number {
	return Math.sqrt(2 / fanIn) * (Math.random() - 0.5) * 2;
}

export function softmax(z: number[]) {
	const maxZ = Math.max(...z);
	const expZ = z.map((v) => Math.exp(v - maxZ));
	const sumExp = expZ.reduce((a, b) => a + b, 0);
	return expZ.map((v) => v / sumExp);
}

export function mult(m1: number[], m2: number[]) {
	if (m1.length !== m2.length) throw new Error('Vector length mismatch');
	return m1.map((x, i) => x * m2[i]);
}

export function cumMult(m1: number[], m2: number[]) {
	if (m1.length !== m2.length) throw new Error('Vector length mismatch');
	let acc = 0;
	for (let i = 0; i < m1.length; i++) acc += m1[i] * m2[i];
	return acc;
}

export function addArrays(a1: number[], a2: number[]) {
	return a1.map((x, i) => x + a2[i]);
}

export function addMatrix(m1: number[][], m2: number[][], add: boolean = true) {
	if (m1.length !== m2.length || m1[0].length !== m2[0].length) throw new Error('Matrices are different sizes');

	const total = Array.from({ length: m1.length }, () => new Array(m1[0].length).fill(0));

	if (add)
		for (let i = 0; i < m1.length; i++) {
			for (let j = 0; j < m1[i].length; j++) {
				total[i][j] = m1[i][j] + m2[i][j];
			}
		}
	else
		for (let i = 0; i < m1.length; i++) {
			for (let j = 0; j < m1[i].length; j++) {
				total[i][j] = m1[i][j] - m2[i][j];
			}
		}

	return total;
}

export function matrixByScalar(m1: number[][], s: number) {
	const output = Array.from({ length: m1.length }, () => new Array(m1[0].length).fill(0));

	for (let i = 0; i < m1.length; i++) for (let j = 0; j < m1[i].length; j++) output[i][j] = m1[i][j] * s;

	return output;
}

export function cost(a: number[], desired: number) {
	let acc = 0;
	for (let i = 0; i < a.length; i++) {
		acc += desired == acc ? a[i] * a[i] : (a[i] - 1) * (a[i] - 1);
	}

	return acc;
}
