import { cumMult, heInit } from '../maths.ts';
import { Layer } from './layers.ts';

export class Node {
	value: number = 0;
	z: number = 0;
	bias: number;

	edges: Edge[] = [];

	get weightMatrix() {
		return this.edges.map((x) => x.weight);
	}

	set weightMatrix(matrix: number[]) {
		for (let i = 0; i < matrix.length; i++) this.edges[i].weight = matrix[i];
	}

	constructor({ bias, prev }: { bias?: number; prev?: Layer }) {
		this.bias = bias ?? Math.random() * 0.01;

		// create an edge for every node in the previous layer
		if (prev) {
			// the edge weight is set to a range according to He initialisation
			for (const node of prev.nodes) this.edges.push(new Edge(this, node, heInit(prev.nodes.length)));
		}
	}
}

export class Edge {
	constructor(public input: Node, public output: Node, public weight: number) {}
}
