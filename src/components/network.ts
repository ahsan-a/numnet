import { InputLayer, HiddenLayer, OutputLayer, LayerMatrix, Layer } from './layers.ts';

export class Network {
	inputLayer: InputLayer;
	hiddenLayers: HiddenLayer[];
	outputLayer: OutputLayer;

	constructor({
		inputNodes,
		hiddenLayers,
		hiddenNodes,
		outputNodes,
		layers,
	}: {
		inputNodes: number;
		hiddenLayers: number;
		hiddenNodes: number;
		outputNodes: number;
		layers?: LayerMatrix[];
	}) {
		this.inputLayer = new InputLayer(inputNodes, 0);
		// populate hidden layers

		this.hiddenLayers = [new HiddenLayer(hiddenNodes, 1, this.inputLayer)];
		for (let i = 2; i <= hiddenLayers; i++) this.hiddenLayers.push(new HiddenLayer(hiddenNodes, i, this.hiddenLayers[i - 2]));

		this.outputLayer = new OutputLayer(outputNodes, -1, this.hiddenLayers.at(-1));

		if (layers?.length) this.load(layers);
	}

	getLayer(i: number) {
		if (i === 0) return this.inputLayer;
		if (i < 0) return this.outputLayer;
		if (this.hiddenLayers.length >= i) return this.hiddenLayers[i - 1];
		else return this.outputLayer;
	}

	run(image: Uint8Array) {
		this.inputLayer.populateNodes(image);

		for (const layer of this.hiddenLayers) {
			layer.computeValues(this.getLayer(layer.index - 1));
		}

		return this.outputLayer.computeValues(this.hiddenLayers.at(-1) as HiddenLayer);
	}

	backProp(desired: number) {
		const gradients: LayerMatrix[] = [this.outputLayer.computeGradients(this, desired)];
		for (let i = this.hiddenLayers.length - 1; i >= 0; i--) {
			gradients.unshift(this.hiddenLayers.at(i)!.computeGradients(this, gradients[0].dL));
		}

		return gradients;
	}

	getModel() {
		const layers: LayerMatrix[] = [];
		layers.push(this.inputLayer.layerMatrix);
		for (const layer of this.hiddenLayers) layers.push(layer.layerMatrix);
		layers.push(this.outputLayer.layerMatrix);
		return {
			layers,
			inputNodes: this.inputLayer.nodes.length,
			hiddenLayers: this.hiddenLayers.length,
			hiddenNodes: this.hiddenLayers[0].nodes.length,
			outputNodes: this.outputLayer.nodes.length,
		};
	}

	load(layers: LayerMatrix[]) {
		this.inputLayer.layerMatrix = layers[0];

		for (let i = 0; i < this.hiddenLayers.length; i++) {
			this.hiddenLayers[i].layerMatrix = layers[i + 1];
		}
		this.outputLayer.layerMatrix = layers.at(-1)!;
	}
}
