import { Network } from './src/components/network.ts';
import { loadMnistImages, loadMnistLabels, printImage } from './src/parser.ts';
import { test } from './src/tester.ts';
import { train } from './src/trainer.ts';

// TRAIN MODEL
const net = new Network({
	inputNodes: 784,
	hiddenLayers: 3,
	hiddenNodes: 128,
	outputNodes: 10,
});
const images = loadMnistImages();
const labels = loadMnistLabels();
console.log(net.getModel());
train(net, images, labels);

// // TEST MODEL
// const net = new Network(JSON.parse(Deno.readTextFileSync('./models/1756071501087')));
// const images = loadMnistImages(true);
// const labels = loadMnistLabels(true);
// test(net, images, labels);
