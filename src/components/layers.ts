import { cumMult, mult, lRelu, dlRelu, softmax } from '../maths.ts';
import { Network } from './network.ts';
import { Node } from './nodes.ts';

export interface LayerMatrix {
	dW: number[][];
	dL: number[];
}

export class Layer {
	nodes: Node[] = [];

	constructor(nodeCount: number, public index: number, public prev?: Layer) {
		// populate layer with n nodes
		for (let i = 0; i < nodeCount; i++) this.nodes.push(new Node({ prev }));
	}

	get valMatrix() {
		return this.nodes.map((x) => x.value);
	}

	set valMatrix(values: number[]) {
		for (let i = 0; i < values.length; i++) {
			this.nodes[i].value = values[i];
		}
	}

	get zMatrix() {
		return this.nodes.map((x) => x.z);
	}

	get biasMatrix() {
		return this.nodes.map((x) => x.bias);
	}

	set biasMatrix(biases: number[]) {
		for (let i = 0; i < biases.length; i++) {
			this.nodes[i].bias = biases[i];
		}
	}

	get weightMatrix() {
		return this.nodes.map((x) => x.weightMatrix);
	}

	set weightMatrix(matrix: number[][]) {
		for (let i = 0; i < matrix.length; i++) this.nodes[i].weightMatrix = matrix[i];
	}

	set layerMatrix({ dW, dL }: LayerMatrix) {
		this.biasMatrix = dL;
		this.weightMatrix = dW;
	}

	get layerMatrix(): LayerMatrix {
		return {
			dL: this.biasMatrix,
			dW: this.weightMatrix,
		};
	}
}

export class InputLayer extends Layer {
	populateNodes(image: Uint8Array) {
		for (let i = 0; i < image.length; i++) {
			this.nodes[i].value = image[i];
		}
	}
}

export class HiddenLayer extends Layer {
	computeValues(prev: Layer) {
		const prevMatrix = prev.valMatrix;
		for (const node of this.nodes) {
			node.z = cumMult(prevMatrix, node.weightMatrix);
			node.value = lRelu(node.z + node.bias);
		}
	}

	computeGradients(net: Network, nextDelta: number[]): LayerMatrix {
		const dZ: number[] = [];
		const dW: number[][] = [];

		const prevA = net.getLayer(this.index - 1).valMatrix;
		const currZ = this.zMatrix;
		const nextW = net.getLayer(this.index + 1).weightMatrix;

		// for every node
		for (let i = 0; i < currZ.length; i++) {
			//da(n)/dz(n) - deriviative of activation function
			const dCurrActiv = dlRelu(currZ[i]);

			// for every node in the next layer
			let accDelta = 0;
			for (let j = 0; j < nextW.length; j++) {
				// dL/dz(n) * dz(n+1)/da(n) * da(n)/dz(n)
				accDelta += nextDelta[j] * nextW[j][i] * dCurrActiv;
			}
			dZ.push(accDelta);

			const newWeights: number[] = [];
			for (let k = 0; k < prevA.length; k++) newWeights.push(accDelta * prevA[k]);
			dW.push(newWeights);
		}

		return { dW, dL: dZ };
	}
}

export class OutputLayer extends Layer {
	computeValues(prev: Layer) {
		const prevMatrix = prev.valMatrix;

		for (const node of this.nodes) {
			node.z = cumMult(prevMatrix, node.weightMatrix);
			node.value = node.z + node.bias;
		}

		this.valMatrix = softmax(this.valMatrix);
		return this.valMatrix;
	}

	dLoss(desired: number) {
		return this.valMatrix.map((x, i) => (i == desired ? x - 1 : x));
	}

	computeGradients(net: Network, desired: number): LayerMatrix {
		const dL = this.dLoss(desired);

		const hA = net.hiddenLayers.at(-1)!.valMatrix;

		const dW: number[][] = [];
		for (let i = 0; i < dL.length; i++) {
			dW[i] = [];
			for (let j = 0; j < hA.length; j++) {
				dW[i][j] = dL[i] * hA[j];
			}
		}

		return { dW, dL };
	}
}
