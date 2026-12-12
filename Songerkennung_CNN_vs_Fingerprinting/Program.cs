using Songerkennung_CNN_vs_Fingerprinting.CNN;
using Songerkennung_CNN_vs_Fingerprinting.CNN.Training;

const int songCount = 15;

string datasetDirectory = Path.Combine(AppContext.BaseDirectory, "Dataset");
string[] songFiles = Directory.GetFiles(datasetDirectory, "*.mp3").OrderBy(file => file, StringComparer.OrdinalIgnoreCase).Take(songCount).ToArray();
string[] labels = songFiles.Select(file => Path.GetFileNameWithoutExtension(file)).ToArray();

var trainingOptions = new TrainingOptions();

var model = new CNN(songCount);
var trainer = new Trainer(model, trainingOptions, labels);

trainer.Train(3);