namespace Songerkennung_CNN_vs_Fingerprinting.CNN.Loss
{
    // Kreuzentropie zur Berechnung des Loss
    public static class CrossEntropy
    {
        public static float Calculate(Tensor logits, int label)
        {
            double max = logits.Data.Max(), sum = 0;

            foreach (float value in logits.Data)
                sum += Math.Exp(value - max);

            return (float)(max - logits.Data[label] + Math.Log(sum));
        }

        public static Tensor Backward(Tensor logits, int label)
        {
            var probabilities = MathEx.Softmax(logits.Data);
            var gradient = new Tensor(logits.Length);

            Array.Copy(probabilities, gradient.Data, probabilities.Length);
            gradient.Data[label] -= 1;

            return gradient;
        }
    }
}
