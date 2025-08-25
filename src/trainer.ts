import { Layer, LayerMatrix } from './components/layers.ts';
import { Network } from './components/network.ts';
import { printImage } from './parser.ts';
import { addArrays, addMatrix, cost, matrixByScalar } from './maths.ts';

export function train(net: Network, images: Uint8Array[], labels: Uint8Array) {
	const BATCH_SIZE = 10;
	function ETA(i: number) {
		if (i < 30000) return 0.005;
		if (i < 45000) return 0.0005;
		return 0.0001;
	}

	for (let i = 0; i < images.length / BATCH_SIZE; i++) {
		// get gradients in batches of 10
		const gradients: LayerMatrix[][] = [];
		let correct = 0;
		for (let j = 0; j < BATCH_SIZE; j++) {
			const currentI = i * BATCH_SIZE + j;

			const output = net.run(images[currentI]);
			gradients.push(net.backProp(labels[currentI]));

			if (output.indexOf(Math.max(...output)) == labels[currentI]) correct++;
		}

		let bar = '';
		for (let i = 0; i < correct; i++) bar += '███';
		for (let i = 0; i < 10 - correct; i++) bar += '---';
		console.log(`${bar}      Iteration ${i * 10}, accuracy ${correct}0%`);

		const positiveGrad = structuredClone(gradients[0]);

		// accumulate weights and biases
		for (let outIndex = 1; outIndex < gradients.length; outIndex++) {
			for (let layer = 0; layer < gradients[outIndex].length; layer++) {
				positiveGrad[layer].dL = addArrays(positiveGrad[layer].dL, gradients[outIndex][layer].dL);
				positiveGrad[layer].dW = addMatrix(positiveGrad[layer].dW, gradients[outIndex][layer].dW);
			}
		}

		for (let layer = 0; layer < positiveGrad.length; layer++) {
			// average them

			positiveGrad[layer].dL = positiveGrad[layer].dL.map((x) => x / BATCH_SIZE);
			positiveGrad[layer].dW = matrixByScalar(positiveGrad[layer].dW, 1 / BATCH_SIZE);

			const currentLayer = net.getLayer(layer + 1);

			// gradient descent proportional to our learning rate (ETA)
			currentLayer.biasMatrix = addArrays(
				currentLayer.biasMatrix,
				positiveGrad[layer].dL.map((x) => x * -ETA(i * 10))
			);
			currentLayer.weightMatrix = addMatrix(currentLayer.weightMatrix, matrixByScalar(positiveGrad[layer].dW, -ETA(i * 10)));
		}
	}

	// output to file once finished training
	const model = net.getModel();

	Deno.writeTextFileSync(`./models/${Date.now()}`, JSON.stringify(model), { create: true });
}
