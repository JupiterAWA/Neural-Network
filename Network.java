class Network {
    /*
      Simple dense neural network. Can be trained supervised or in reinforcement style
	  
      Methods:
      Network(int[] neuronsPerLayer) creates a network with as many neurons as told in each layer
      run(double[] inputs)
      get/set's for (hidden/output)ActivationFunction and learning rate
      train(double[] inputs, double[] expectedOutputs) supervised training
      train(double[] inputs, int action, double reward) reinforcement learning
      trainOnOutputDeltas(double[] inputs, double[] outputDeltas) e.g. for CNNs. skips the delta evaluation for the output layer
      trainOnOutputDeltasAndGetInputError(double[] inputs, double[] outputDeltas) same as above + returns own input deltas (e.g. for next layer in CNN)
      saveToFile(String fileName) throws IOException saves the networks architecture as well as weights for later usage
      loadFromFile(String fileName) throws IOException loads a saved network and changes itself (architecture, weights, biases). correct architecture of file is neccessary.
      
      All these methods are proven to work. Any occuring errors are due to wrong usage
    */
    
    public static final int ACTIVATION_FUNCTION_ReLu = 1;
    public static final int ACTIVATION_FUNCTION_LeakyReLu = 2;
    public static final int ACTIVATION_FUNCTION_TanH = 3;
    public static final int ACTIVATION_FUNCTION_Sigmoid = 4;
    public static final int ACTIVATION_FUNCTION_Linear = 5;
    public static final int ACTIVATION_FUNCTION_SoftMax = 6;
    
    private Layer[] layers;
    private int inputs, hiddenActivationFunction = 2, outputActivationFunction = 6; // standarts are leaky ReLu for hidden layers and softmax for output
    private double ŋ = 0.001;
    
    public Network(int[] neuronsInLayers) {
	inputs = neuronsInLayers[0]; // Save the inputs for later
	
	// Create the layers
	layers = new Layer[neuronsInLayers.length - 1];
	for (int x = 0; x < neuronsInLayers.length - 1; x++) {
	    layers[x] = new Layer(neuronsInLayers[x], neuronsInLayers[x + 1]);
	}
    }

    public double[] run(double[] inputs) {
        for (int layerIndex = 0; layerIndex < layers.length; layerIndex++) {
	    inputs = layers[layerIndex].run(inputs);

	    int function = (layerIndex < layers.length - 1) ? hiddenActivationFunction : outputActivationFunction; // the activation function
	    for (int x = 0; x < inputs.length; x++) {
		inputs[x] = activationFunction(inputs[x], function);
	    }

	    if (function == ACTIVATION_FUNCTION_SoftMax) { // softmax inputs if neccessary
		inputs = softMax(inputs);
	    }
	}

	return inputs;
    }

    public void setHiddenActivationFunction(int f) { hiddenActivationFunction = f; }
    public void setOutputActivationFunction(int f) { outputActivationFunction = f; }
    public void setLearningRate(double l) { ŋ = l; }

    public int getHiddenActivationFunction() { return hiddenActivationFunction; }
    public int getOutputActivationFunction() { return outputActivationFunction; }
    public double getLearningRate() { return ŋ; }

    public void train(double[] inputs, double[] expectedOutputs) { // supervised learning
	// Run the network and save preactivations as well as activations
	double[][] preActivationValues = null;
	double[][] activations = null;

	{ // get the activations
	    double[][][] a = getActivations(inputs);
	    preActivationValues = a[0];
	    activations = a[1];
	}

	// Calculate the deltas for the layers (backwards)
	double[][] deltas = new double[layers.length][];
	int lastLayerI = layers.length - 1;

	double[] outputDeltas = getOutputDeltas(lastLayerI, preActivationValues, activations, expectedOutputs); // get output deltas
        deltas = getHiddenDeltas(lastLayerI, preActivationValues, outputDeltas); // get hidden deltas
	
	updateParametersUsingDeltas(inputs, activations, deltas); // update the network
    }

    public void train(double[] inputs, int action, double reward) { // reinforcement learning
	// Run the network and save preactivations and activations
	double[][] preActivationValues = null;
	double[][] activations = null;

	{ // get the activations
	    double[][][] a = getActivations(inputs);
	    preActivationValues = a[0];
	    activations = a[1];
	}

	// Calculate the deltas for the layers (backwards)
	double[][] deltas = new double[layers.length][];
	int lastLayerI = layers.length - 1;

	double[] outputDeltas = getOutputDeltas(lastLayerI, activations, action, reward); // get output deltas
	deltas = getHiddenDeltas(lastLayerI, preActivationValues, outputDeltas); // get hidden deltas

	updateParametersUsingDeltas(inputs, activations, deltas); // update the network
    }

    public void trainOnOutputDeltas(double[] inputs, double[] outputDeltas) {
	double[][] preActivationValues = null;
	double[][] activations = null;

	{ // get the activations
	    double[][][] a = getActivations(inputs);
	    preActivationValues = a[0];
	    activations = a[1];
	}

	double[][] deltas = new double[layers.length][];
	int lastLayerI = layers.length - 1;

	deltas = getHiddenDeltas(lastLayerI, preActivationValues, outputDeltas); // get hidden deltas

	updateParametersUsingDeltas(inputs, activations, deltas); // update the network
    }

    public double[] trainOnOutputDeltasAndGetInputError(double[] inputs, double[] outputDeltas) {
	double[][] preActivationValues = null;
	double[][] activations = null;

	{ // get the activations
	    double[][][] a = getActivations(inputs);
	    preActivationValues = a[0];
	    activations = a[1];
	}

	double[][] deltas = new double[layers.length][];
	int lastLayerI = layers.length - 1;

	deltas = getHiddenDeltas(lastLayerI, preActivationValues, outputDeltas); // get hidden deltas

	updateParametersUsingDeltas(inputs, activations, deltas); // update the network

	return computeInputError(deltas, preActivationValues);
    }
    
    private double[][][] getActivations(double[] inputs) {
	// returns the activations as well as the pre activation function activations
	double[][] preActivationValues = new double[layers.length][];
	double[][] activations = new double[layers.length][];
	double[] layerResults = inputs;

	for (int x = 0; x < layers.length; x++) {
	    preActivationValues[x] = layers[x].run(layerResults);
	    activations[x] = new double[layers[x].countNeurons()];

	    int function = (x < layers.length - 1) ? hiddenActivationFunction : outputActivationFunction; // activation function
	    for (int r = 0; r < layers[x].countNeurons(); r++) {
		activations[x][r] = activationFunction(preActivationValues[x][r], function);
	    }
	    
	    if (function == ACTIVATION_FUNCTION_SoftMax) { // softmax inputs if neccessary
		activations[x] = softMax(activations[x]);
	    }
	    
	    layerResults = activations[x];
	}

	return new double[][][] {preActivationValues, activations};
    }

    private double[] getOutputDeltas(int lastLayerI, double[][] preActivationValues, double[][] activations, double[] outputs) { // returns the output deltas (formula: (actualOutput - output) * activationFunction'(neuron activation))
	int nc = layers[lastLayerI].countNeurons(); // neuron count
	double[] delta = new double[nc];

        for (int x = 0; x < nc; x++) {
	    double eo = outputs[x]; // expected output
	    double o = activations[lastLayerI][x]; // output from the neuron
	    double afd = activationFunctionDerivative(preActivationValues[lastLayerI][x], outputActivationFunction); // derivative(pre activation function output of the neuron)
	    
	    delta[x] = (o - eo) * afd;
	}

	return delta;
    }

    private double[] getOutputDeltas(int lastLayerI, double[][] activations, int action, double reward) {
	int nc = layers[lastLayerI].countNeurons(); // neuron count
	double[] delta = new double[nc];

        for (int x = 0; x < nc; x++) {
	    if (x != action)
		delta[x] = activations[lastLayerI][x] * reward;		
	    else
		delta[x] = (activations[lastLayerI][x] - 1) * reward;
	}

	return delta;
    }

    private double[][] getHiddenDeltas(int lastLayerI, double[][] preActivationValues, double[] outputDeltas) { // Hidden layers. Formula: delta = SUM(weight(neuron→neuronInNextLayer) * delta(neuronInNextLayer)) * a'(activation)
	double[][] deltas = new double[lastLayerI + 1][];
	deltas[lastLayerI] = outputDeltas;
	
	for (int l = lastLayerI - 1; l >= 0; l--) {
	    int nc = layers[l].countNeurons(); // neuron count
	    double[] delta = new double[nc];

	    int fl = l;

	    for (int n = 0; n < nc; n++) {
		double afd = activationFunctionDerivative(preActivationValues[fl][n], hiddenActivationFunction);
		double sum = 0;
		
		for (int p = 0; p < layers[fl + 1].countNeurons(); p++)
		    sum += deltas[fl + 1][p] * layers[fl + 1].getWeight(n, p);
		
		delta[n] = sum * afd;
	    }
		
	    deltas[l] = delta;
	}

	return deltas;
    }

    private double[] computeInputError(double[][] deltas, double[][] preActivationValues) {
	double[] error = new double[inputs];

        for (int n = 0; n < error.length; n++) {
	    double sum = 0;

	    for (int p = 0; p < layers[0].countNeurons(); p++)
		sum += deltas[0][p] * layers[0].getWeight(n, p);

	    error[n] = sum;
	}
	
	return error;
    }

    private void updateParametersUsingDeltas(double[] inputs, double[][] activations, double[][] deltas) { // Change the parameters using the deltas
	for (int l = 0; l < layers.length; l++) {
	    int fl = l;
	    for (int n = 0; n < layers[fl].countNeurons(); n++) {
		// Change the bias: bias -= ŋ * deltas[l][n]
		layers[fl].setBias(n, layers[fl].getBias(n) - ŋ * deltas[fl][n]);

		for (int p = 0; p < ((fl == 0) ? inputs.length : layers[fl - 1].countNeurons()); p++) {
		    // Change the weight: weight(p→n) -= ŋ * deltas[l][n] * activation(p)
		    layers[fl].setWeight(p, n, layers[fl].getWeight(p, n) - ŋ * deltas[fl][n] * ((fl == 0) ? inputs[p] : activations[fl - 1][p]));
		}
	    }
	}
    }

    public void saveToFile(String fileLocation) throws java.io.IOException {
	java.io.File file = new java.io.File(fileLocation);
	if (!file.createNewFile()) { // create the file
	    // if the file already exists delete and recreate it
	    file.delete();
	    file.createNewFile();
	}

	// Write into the file
	java.io.FileWriter writer = new java.io.FileWriter(fileLocation);

	// The activation functions:
	writer.write("hidden activation function: " + hiddenActivationFunction + "\n");
	writer.write("output activation function: " + outputActivationFunction + "\n");
	writer.write("\n");

	// The network structure
	writer.write("network structure:\n");
	writer.write(inputs + " -> ");

	for (int x = 0; x < layers.length; x++) {
	    writer.write(String.valueOf(layers[x].countNeurons()));

	    if (x < layers.length - 1) { // seperate each layer by a " -> " (not behind the last layer)
		writer.write(" -> ");
	    }
	}

	writer.write("\n\nbiases:\n");

	// the biases. each layer has its own line
	for (Layer l : layers) {
	    for (int x = 0; x < l.countNeurons(); x++) {
		writer.write(String.valueOf(l.getBias(x)));

		if (x < l.countNeurons() - 1) {
		    writer.write(", ");
		}
	    }

	    writer.write("\n");
	}

	// The weights: each neuron has its own line, layers are seperated by an empty line
	writer.write("\nweights:\n");

	for (int l = 0; l < layers.length; l++) {
	    for (int x = 0; x < layers[l].countNeurons(); x++) {
		for (int y = 0; y < ((l == 0) ? inputs : layers[l - 1].countNeurons()); y++) {
		    writer.write(String.valueOf(layers[l].getWeight(y, x) + ", "));
		}

		writer.write("\n");
	    }

	    writer.write("\n");
	}
	
	writer.close();
    }

    public void loadFromFile(String fileLocation) throws java.io.IOException {
	java.io.File file = new java.io.File(fileLocation);
	java.util.Scanner scanner = new java.util.Scanner(file);

	// Reading the file and create a string from its content
	String fileContent = "";
	while (scanner.hasNextLine()) {
	    fileContent = fileContent + scanner.nextLine() + "\n";
	}

	scanner.close();

	// Extracting the activation functions
	hiddenActivationFunction = Integer.parseInt(fileContent.split("hidden activation function: ")[1].split("\n")[0]);
	outputActivationFunction = Integer.parseInt(fileContent.split("output activation function: ")[1].split("\n")[0]);
	
	// Extracting the structure from the network
	String structure = fileContent.split("network structure:\n")[1].split("\n")[0];
	String[] neuronString = structure.split(" -> ");
	int[] neurons = new int[neuronString.length];

	for (int x = 0; x < neurons.length; x++) { neurons[x] = Integer.parseInt(neuronString[x]); }

	inputs = neurons[0];
	layers = new Layer[neurons.length - 1]; // recreating the layers array

	for (int x = 0; x < layers.length; x++) { layers[x] = new Layer(neurons[x], neurons[x + 1]); } // filling the layer
	
	{ // Reading the biases
	    // extract the bias string
	    String biases = fileContent.split("biases:\n")[1].split("\nweights:")[0];

	    // Set the biases to the extracted values
	    for (int l = 0; l < layers.length; l++) {
		int neuronCount = layers[l].countNeurons();
		String biasesInLayer = biases.split("\n")[l];
		
		for (int n = 0; n < neuronCount; n++) {
		    layers[l].setBias(n, Double.parseDouble(biasesInLayer.split(", ")[n]));
		}
	    }
	}

	// extract the weight string
	String weights = fileContent.split("weights:\n")[1];

	for (int l = 0; l < layers.length; l++) {
	    int neuronCount = layers[l].countNeurons();
	    String weightsInLayer = weights.split("\n\n")[l];

	    for (int n = 0; n < neuronCount; n++) {
		int neuronCount2 = (l == 0) ? inputs : layers[l - 1].countNeurons();
		String[] weightsForNeuron = weightsInLayer.split("\n")[n].split(", ");

		for (int p = 0; p < neuronCount2; p++) {
		    layers[l].setWeight(p, n, Double.parseDouble(weightsForNeuron[p]));
		}
	    }
	}
    }

    private double activationFunction(double x, int function) {
	double a = 0;

	switch (function) {
	case ACTIVATION_FUNCTION_ReLu:
	    a = Math.max(0, x);
	    break;
	case ACTIVATION_FUNCTION_LeakyReLu:
	    a = Math.max(0.1 * x, x);
	    break;
	case ACTIVATION_FUNCTION_TanH:
	    a = Math.tanh(x);
	    break;
	case ACTIVATION_FUNCTION_Sigmoid:
	    a = 1 / (1 + Math.exp(-x));
	    break;
	case ACTIVATION_FUNCTION_Linear:
	    a = x;
	    break;
	case ACTIVATION_FUNCTION_SoftMax:
	    a = x;
	    break;
	}

	return a;
    }

    private double activationFunctionDerivative(double x, int function) {
	double a = 0;

	switch (function) {
	case ACTIVATION_FUNCTION_ReLu:
	    a = (x < 0) ? 0 : 1;
	    break;
	case ACTIVATION_FUNCTION_LeakyReLu:
	    a = (x < 0) ? 0.1 : 1;
	    break;
	case ACTIVATION_FUNCTION_TanH:
	    a = -(Math.tanh(x) * Math.tanh(x)) + 1;
	    break;
	case ACTIVATION_FUNCTION_Sigmoid:
	    double s = activationFunction(x, function);
	    a = s * (1 - s);
	    break;
	case ACTIVATION_FUNCTION_Linear:
	    a = 1;
	    break;
	case ACTIVATION_FUNCTION_SoftMax:
	    a = 1; // Making sure to use Cross Entropy loss and not Mean Squared Error for softMax
	    break;
	}

	return a;	
    }

    private double[] softMax(double[] values) { // softmax function
	double[] outputs = new double[values.length];

	// get the sum and max values
	double sum = 0, max = -Double.MAX_VALUE;
	double[] expValues = new double[values.length];
	
	for (int x = 0; x < values.length; x++) max = Math.max(max, values[x]); // find the max (prevents inifity values at high numbers)
	for (int x = 0; x < values.length; x++) { // get the sum of the exponentials (save exponentials for later to reduce redundancy)
	    double e = Math.exp(values[x] - max);
	    sum += e;
	    expValues[x] = e;
	}
	
	for (int x = 0; x < values.length; x++) { // iterate over whole array
	    outputs[x] = expValues[x] / sum;
	}
	
	return outputs;
    }

    class Layer {
	private double[] biases;
	private double[][] weights;
	
	public Layer(int previousNeurons, int neurons) {
	    biases = new double[neurons];
	    weights = new double[previousNeurons][neurons];
	    
	    for (int y = 0; y < neurons; y++) {
		biases[y] = (Math.random() - 0.5) * 0.2; // Random value -0.1..0.1

		for (int x = 0; x < previousNeurons; x++) {
		    weights[x][y] = (Math.random() - 0.5) * 0.2; // Random value -0.1..0.1
		}
	    }
	}

	public double[] run(double[] inputs) {
	    double[] results = new double[biases.length];

	    for (int y = 0; y < biases.length; y++) {
		results[y] = biases[y];
		
		for (int x = 0; x < weights.length; x++) {
		    results[y] += inputs[x] * weights[x][y];
		}
	    }

	    return results;
	}

	public void setWeight(int in, int neuron, double newWeight) { weights[in][neuron] = newWeight; }
	public double getWeight(int in, int neuron) { return weights[in][neuron]; }
	public void setBias(int index, double newBias) { biases[index] = newBias; }
	public double getBias(int index) { return biases[index]; }
	public int countNeurons() { return biases.length; }
    }

    public javax.swing.JPanel visualize() {
	javax.swing.JPanel drawing = new javax.swing.JPanel(null) {
	    @Override
	    protected void paintComponent(java.awt.Graphics g) {
		super.paintComponent(g);

		java.awt.Color white = java.awt.Color.WHITE;
		java.awt.Color black = java.awt.Color.BLACK;

		int width = getWidth();
		int height = getHeight();

		g.setColor(white);
		g.fillRect(0, 0, width, height);

		int layerCount = layers.length + 1;
		int widthPerLayer = width / layerCount;

		g.setColor(black);

		java.util.ArrayList<int[]> positions = new java.util.ArrayList<>();

		{ // Draw the input layer
		    double heightPerNeuron = height / (double) inputs;
		    int size = (int) Math.max(Math.min(widthPerLayer, heightPerNeuron) / 10.0, 1);
		    
		    for (int x = 0; x < inputs; x++) {
			int[] position = new int[] {(int) (widthPerLayer / 2.0 + size / 2.0), (int) (x * heightPerNeuron + heightPerNeuron / 2.0 + size / 2.0)};
			
			g.fillOval(position[0] - size / 2, position[1] - size / 2, size, size);
			positions.add(position);
		    }
		}

		// Draw all the other layers
		for (int x = 1; x <= layers.length; x++) {		    
		    double heightPerNeuron = height / (double) layers[x - 1].countNeurons();
		    int size = (int) Math.max(Math.min(widthPerLayer, heightPerNeuron) / 10, 1);

		    java.util.ArrayList<int[]> newPositions = new java.util.ArrayList<>();

		    for (int y = 0; y < layers[x - 1].countNeurons(); y++) {
			g.setColor(black);
			
			int[] position = new int[] {(int) (widthPerLayer * x + widthPerLayer / 2.0 + size / 2.0), (int) (y * heightPerNeuron + heightPerNeuron / 2.0 + size / 2.0)};
			newPositions.add(position);
			
			g.fillOval(position[0] - size / 2, position[1] -  size / 2, size, size);

			Graphics2D g2 = (Graphics2D) g;
			for (int z = 0; z < positions.size(); z++) {
			    int[] pos = positions.get(z);
			    float weight = (float) layers[x - 1].getWeight(z, y);
			    
			    g2.setStroke(new BasicStroke(Math.min(Math.abs(weight) * 10, 10)));
			    g2.setColor(weight < 0 ? new java.awt.Color(255, 0, 0) : new java.awt.Color(0, 0, 255));
			    g2.drawLine(pos[0], pos[1], position[0], position[1]);
			}
		    }

		    positions = newPositions;
		}
	    }
	};

	int lastLayerNeurons = inputs;
	int neuronCount = inputs;
	int weightCount = 0;

	for (Layer l : layers) {
	    int neurons = l.countNeurons();
	    
	    weightCount += lastLayerNeurons * neurons;
	    neuronCount += neurons;
	    lastLayerNeurons = neurons;
	}

	javax.swing.JPanel mainPanel = new javax.swing.JPanel();
	mainPanel.setLayout(new javax.swing.OverlayLayout(mainPanel));

	javax.swing.JLabel label = new javax.swing.JLabel("<html>Neurons: " + neuronCount + "<br/>Weights: " + weightCount + "</html>");
	label.setForeground(java.awt.Color.BLACK);
	label.setAlignmentX(0.01f);
	label.setAlignmentY(0.01f);
	mainPanel.add(label);

	mainPanel.add(drawing);
	return mainPanel;
    }
}
