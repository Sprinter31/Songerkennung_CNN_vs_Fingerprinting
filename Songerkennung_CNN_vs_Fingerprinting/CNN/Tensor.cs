namespace Songerkennung_CNN_vs_Fingerprinting.CNN
{
    // Ein Datentyp der ein mehrdimensionales Array darstellt
    public class Tensor
    {
        public float[] Data { get; } // Alle Werte in einem eindimensionalem Array
        public int[] Shape { get; } // Gibt die Dimensionen an
        public int[] Strides { get; } // Gibt an wie viele Werte in Data übersprüngen werden müssen, um eine Dimension höher zu kommen
        public int Rank => Shape.Length;
        public int Length => Data.Length;

        public Tensor(params int[] shape)
        {
            Shape = (int[])shape.Clone();
            Strides = new int[shape.Length];

            int size = 1;
            for (int i = shape.Length - 1; i >= 0; i--) // Von hinten erhöht sich Strides jeweils
            {
                Strides[i] = size;
                size *= shape[i];
            }

            Data = new float[size];
        }

        // Gibt den Index für das Data-Array zurück
        private int GetIndexInData(int[] indices)
        {
            if (indices.Length != Rank)
                throw new ArgumentException("Invalid number of indices");

            int index = 0;
            for (int i = 0; i < Rank; i++)
            {
                if (indices[i] < 0 || indices[i] >= Shape[i])
                    throw new IndexOutOfRangeException();

                index += indices[i] * Strides[i];
            }

            return index;
        }

        // Gibt der Klasse einen Index Zugriff
        public float this[params int[] indices]
        { 
            get => Data[GetIndexInData(indices)]; 
            set => Data[GetIndexInData(indices)] = value;
        }

        private int GetIndexInData(int channel, int row, int column)
        {
            if (Rank != 3)
                throw new ArgumentException("Expected a 3D tensor.");

            if ((uint)channel >= (uint)Shape[0] || (uint)row >= (uint)Shape[1] || (uint)column >= (uint)Shape[2]) // uint Konvertierung ermöglicht die Prüfung auf negative und zu große Indizes mit einem einzigen Vergleich
                throw new IndexOutOfRangeException();

            return channel * Strides[0] + row * Strides[1] + column /* *Strides[2] */;
        }

        // Verhindert das Allokieren eines extra Arrays für convolutional und pooling Layers
        public float this[int channel, int row, int column] 
        { 
            get => Data[GetIndexInData(channel, row, column)]; 
            set => Data[GetIndexInData(channel, row, column)] = value; 
        }

        public Tensor Clone()
        {
            var clone = new Tensor(Shape);
            Array.Copy(Data, clone.Data, Data.Length);
            return clone;
        }
    }
}

