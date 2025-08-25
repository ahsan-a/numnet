export function loadMnistImages(testing = false) {
	const imageBuffer = Deno.readFileSync(testing ? './archive/t10k-images.idx3-ubyte' : './archive/train-images.idx3-ubyte');
	const dv = new DataView(imageBuffer.buffer);

	// parse numbers
	const numImages = dv.getInt32(4);
	const numRows = dv.getInt32(8);
	const numCols = dv.getInt32(12);

	const images: Uint8Array[] = [];
	const imageSize = numRows * numCols;
	let offset = 16;

	for (let i = 0; i < numImages; i++) {
		const img = new Uint8Array(imageBuffer.buffer, offset, imageSize);
		images.push(new Uint8Array(img)); // copy slice
		offset += imageSize;
	}

	return images;
}

export function loadMnistLabels(testing = false) {
	const labelBuffer = Deno.readFileSync(testing ? './archive/t10k-labels.idx1-ubyte' : './archive/train-labels.idx1-ubyte');
	const dv = new DataView(labelBuffer.buffer);

	const numItems = dv.getInt32(4, false);
	return new Uint8Array(labelBuffer.buffer, 8, numItems);
}

export function printImage(img: Uint8Array | number[], size = 28) {
	let out = '';
	for (let i = 0; i < size; i++) {
		for (let j = 0; j < size; j++) {
			const pixel = img[i * size + j];
			out += pixel > 128 ? '██' : '  '; // detection threshold
		}
		out += '\n';
	}
	console.log(out);
}
