// Port of python/litert_lm_builder/litertlm_peek_main.py: prints the version, system metadata and sections (metadata
// protos in text format) of a .litertlm file, and optionally dumps its sections and a model.toml. Run:
//   dotnet run tools/litertlm_peek/litertlm_peek.cs -- --litertlm_file=model.litertlm [--dump_files_dir=dir]
#:project ../../src/LiteRT.LM.Builder/LiteRT.LM.Builder.csproj
return LiteRT.LM.Builder.LitertlmBuilderCli.PeekMain(args);
