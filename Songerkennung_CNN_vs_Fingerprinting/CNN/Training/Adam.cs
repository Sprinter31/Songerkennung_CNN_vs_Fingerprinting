using System;
using System.Collections.Generic;
using System.Text;

namespace Songerkennung_CNN_vs_Fingerprinting.CNN.Training
{
    public sealed class Adam
    {
        private readonly (Array Values, Array Gradients)[] _parameters;
        private readonly float[][] _m;
        private readonly float[][] _v;
        private int _step;

        private const float Beta1 = 0.9f;
        private const float Beta2 = 0.999f;
        private const float Epsilon = 1e-8f;

        public Adam(params (Array Values, Array Gradients)[] parameters)
        {
            _parameters = parameters;
            _m = new float[parameters.Length][];
            _v = new float[parameters.Length][];

            for (int p = 0; p < parameters.Length; p++)
            {
                var (values, gradients) = parameters[p];

                ArgumentNullException.ThrowIfNull(values);
                ArgumentNullException.ThrowIfNull(gradients);

                if (values.GetType().GetElementType() != typeof(float) ||
                    gradients.GetType().GetElementType() != typeof(float))
                {
                    throw new ArgumentException("Only float arrays are supported.");
                }

                if (values.Rank != gradients.Rank)
                    throw new ArgumentException("Array ranks must match.");

                for (int dimension = 0; dimension < values.Rank; dimension++)
                {
                    if (values.GetLength(dimension) != gradients.GetLength(dimension) ||
                        values.GetLowerBound(dimension) != gradients.GetLowerBound(dimension))
                    {
                        throw new ArgumentException("Array shapes must match.");
                    }
                }

                _m[p] = new float[values.Length];
                _v[p] = new float[values.Length];
            }
        }

        public void Step(float learningRate, int batchSize)
        {
            ArgumentOutOfRangeException.ThrowIfNegativeOrZero(batchSize);

            if (!float.IsFinite(learningRate) || learningRate <= 0)
                throw new ArgumentOutOfRangeException(nameof(learningRate));

            _step++;

            double correction1 = 1 - Math.Pow(Beta1, _step);
            double correction2 = 1 - Math.Pow(Beta2, _step);

            for (int p = 0; p < _parameters.Length; p++)
            {
                var (values, gradients) = _parameters[p];
                var m = _m[p];
                var v = _v[p];

                int[] indices = new int[values.Rank];

                for (int dimension = 0; dimension < indices.Length; dimension++)
                    indices[dimension] = values.GetLowerBound(dimension);

                for (int i = 0; i < values.Length; i++)
                {
                    float gradient = (float)gradients.GetValue(indices)! / batchSize;
                    float weight = (float)values.GetValue(indices)!;

                    m[i] = Beta1 * m[i] + (1 - Beta1) * gradient;
                    v[i] = Beta2 * v[i] + (1 - Beta2) * gradient * gradient;

                    double mHat = m[i] / correction1;
                    double vHat = v[i] / correction2;

                    weight -= (float)(
                        learningRate * mHat / (Math.Sqrt(vHat) + Epsilon));

                    values.SetValue(weight, indices);

                    AdvanceIndices(indices, values);
                }
            }
        }

        private static void AdvanceIndices(int[] indices, Array array)
        {
            // Letzte Dimension zuerst erhöhen, mit Übertrag nach links.
            for (int dimension = indices.Length - 1; dimension >= 0; dimension--)
            {
                if (indices[dimension] < array.GetUpperBound(dimension))
                {
                    indices[dimension]++;
                    return;
                }

                indices[dimension] = array.GetLowerBound(dimension);
            }
        }
    }
}
