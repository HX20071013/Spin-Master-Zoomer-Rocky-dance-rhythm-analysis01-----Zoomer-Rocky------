这是Spin Master PAW Patrol Zoomer Rocky二次开发项目的第三个部分：舞曲节奏分析
在这个部分中，我都已经转换为.wav格式的舞曲音频文件的节奏进行了解析，分别生成了.h和.json两个文件，两首舞曲总共产生了四个工程文件
利用这些工程文件，就可以找出音频每个标志性的节奏点，并根据不同的乐器进行区分。利用这些节奏点，下个阶段的舞蹈动作编排才能顺利完成
除了已经分析完成的文件，我还上传了分析用的工程Python文件《step1_rhythm_analysis.py》。对于这个文件，只需要下载后修改List of audio files to analyze (supports multiple files)下面的音频地址文件和Ensure output directory exists下面的解析后的文件输出地址，就可以将任何你想分析的音频文件处理成STM32可用的.h和建立工程所需的.json总共两个文件。需要注意的是，这个.py文件是为Python3.12编写的，我使用的是Python3.12.6版本，其他3.12版本也是可用的，但我没有在其他Python3（如Python3.14）上测试过，其他版本不一定可靠
当然，我分析的两首舞曲的音频资源来自中国B站MAD社区，如果有人成功获取了最权威的官方版本，也可以用这个程序分析后再次上传，欢迎补充！