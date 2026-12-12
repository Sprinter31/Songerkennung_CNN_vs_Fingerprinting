static class MathEx
{
    public static double Sigmoid(double x)
    {
        return 1 / (1 + Math.Exp(-x));
    }

    public static float Sigmoid(float x)
    {
        return 1 / (1 + (float)Math.Exp(-x));
    }

    public static double SigmoidDerivative(double x)
    {
        double s = Sigmoid(x);
        return s * (1 - s);
    }

    public static float SigmoidDerivative(float x)
    {
        float s = Sigmoid(x);
        return s * (1 - s);
    }

    public static double ReLu(double x)
    {
        return Math.Max(0, x);
    }

    public static float ReLu(float x)
    {
        return Math.Max(0, x);
    }

    public static double ReLuDerivative(double x)
    {
        return x > 0 ? 1 : 0;
    }

    public static float ReLuDerivative(float x)
    {
        return x > 0 ? 1 : 0;
    }

    public static double[] Softmax(double[] values)
    {
        var normalizedValues = new double[values.Length];
        double sum = 0;
        double max = values.Max();
        for (int j = 0; j < values.Length; j++)
            sum += Math.Exp(values[j] - max);
        for (int i = 0; i < values.Length; i++)
            normalizedValues[i] = Math.Exp(values[i] - max) / sum;
        return normalizedValues;
    }

    public static float[] Softmax(float[] values)
    {
        var normalizedValues = new float[values.Length];
        float sum = 0;
        float max = values.Max();
        for (int j = 0; j < values.Length; j++)
            sum += (float)Math.Exp(values[j] - max);
        for (int i = 0; i < values.Length; i++)
            normalizedValues[i] = (float)Math.Exp(values[i] - max) / sum;
        return normalizedValues;
    }

    public static double RandomNormal(Random? random = null)
    {
        random ??= Random.Shared;
        double u1 = 1.0 - random.NextDouble();
        double u2 = 1.0 - random.NextDouble();
        return Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2);
    }
}

