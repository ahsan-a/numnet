import { Network } from './components/network.ts';
import { printImage } from './parser.ts';

export function test(net: Network, images: Uint8Array[], labels: Uint8Array) {
	let correct = 0;
	for (let i = 0; i < images.length; i++) {
		const out = net.run(images[i]);

		const predicted = out.indexOf(Math.max(...out));

		if (labels[i] === predicted) correct++;

		printImage(images[i]);
		console.log(
			`LABEL: ${labels[i]}, PREDICTED: ${predicted}, CORRECT?: ${labels[i] === predicted}, ACCURACY: ${((100 * correct) / i + 1).toFixed(2)}%`
		);
	}
}
