// Port of python/litert_lm_builder/litertlm_builder_cli.py: builds a .litertlm file from components given as
// subcommands, or from a TOML file, and unpacks one. Run:
//   dotnet run tools/litertlm_builder/litertlm_builder.cs -- \
//     system_metadata --str Authors "ODML team" \
//     llm_metadata --path llm.pb \
//     tflite_model --path model.tflite --model_type prefill_decode \
//     sp_tokenizer --path sp.model \
//     output --path output.litertlm
//   dotnet run tools/litertlm_builder/litertlm_builder.cs -- toml --path model.toml output --path output.litertlm
//   dotnet run tools/litertlm_builder/litertlm_builder.cs -- unpack --input model.litertlm --output dir
#:project ../../src/LiteRT.LM.Builder/LiteRT.LM.Builder.csproj
return LiteRT.LM.Builder.LitertlmBuilderCli.Run(args);
