// Prints the LlmMetadata of a .litertlm file. Run: dotnet run tools/inspect_model/dump_metadata.cs -- model.litertlm
#:project ../../src/LiteRT.LM/LiteRT.LM.csproj
using LiteRT.LM.Schema;
Console.WriteLine(Litert.Lm.Proto.LlmMetadata.Parser.ParseFrom(LitertlmReader.ReadAnyLlmMetadataBytes(args[0])));
