#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
从results-qwen-vl-max-new文件夹中提取所有JSON内容并合并到一个JSON文件中
"""

import os
import json
import re
from pathlib import Path

def extract_json_from_text(text):
    """
    从文本中提取JSON内容
    
    Args:
        text (str): 包含JSON的文本
        
    Returns:
        list: 提取到的JSON对象列表
    """
    json_objects = []
    
    # 查找所有被```json和```包围的JSON内容
    json_pattern = r'```json\s*\n(.*?)\n```'
    matches = re.findall(json_pattern, text, re.DOTALL)
    
    for match in matches:
        try:
            # 尝试解析JSON
            json_obj = json.loads(match.strip())
            json_objects.append(json_obj)
        except json.JSONDecodeError as e:
            print(f"JSON解析错误: {e}")
            print(f"问题内容: {match[:100]}...")
            continue
    
    # 如果没有找到```json格式，尝试查找直接的JSON对象
    if not json_objects:
        # 查找所有{}包围的JSON对象
        brace_pattern = r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}'
        brace_matches = re.findall(brace_pattern, text, re.DOTALL)
        
        for match in brace_matches:
            try:
                json_obj = json.loads(match.strip())
                json_objects.append(json_obj)
            except json.JSONDecodeError:
                continue
    
    return json_objects

def process_directory(directory_path, output_file):
    """
    处理目录中的所有文件，提取JSON内容
    
    Args:
        directory_path (str): 输入目录路径
        output_file (str): 输出JSON文件路径
    """
    all_json_data = {}  # 改为字典格式，以套装ID为键
    processed_files = 0
    total_files = 0
    error_files = []
    
    print(f"开始处理目录: {directory_path}")
    print("-" * 60)
    
    # 获取所有.txt文件
    txt_files = []
    for file_path in Path(directory_path).glob("*.txt"):
        txt_files.append(file_path)
    
    total_files = len(txt_files)
    print(f"找到 {total_files} 个.txt文件")
    
    # 按文件名排序
    txt_files.sort(key=lambda x: int(x.stem) if x.stem.isdigit() else float('inf'))
    
    for file_path in txt_files:
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
            
            # 提取JSON内容
            json_objects = extract_json_from_text(content)
            
            if json_objects:
                # 获取文件名（不含扩展名）作为套装ID
                outfit_id = file_path.stem
                
                # 取第一个JSON对象作为该套装的数据
                json_obj = json_objects[0]
                
                # 移除_source_file和套装ID字段（如果存在）
                json_obj.pop('_source_file', None)
                json_obj.pop('套装ID', None)
                
                # 以套装ID为键存储数据
                all_json_data[outfit_id] = json_obj
                
                processed_files += 1
                print(f"处理文件 {file_path.name}: 提取到 {len(json_objects)} 个JSON对象")
            else:
                print(f"警告: 文件 {file_path.name} 中未找到有效的JSON内容")
                error_files.append(file_path.name)
                
        except Exception as e:
            print(f"处理文件 {file_path.name} 时出错: {e}")
            error_files.append(file_path.name)
    
    # 保存结果
    try:
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(all_json_data, f, ensure_ascii=False, indent=2)
        
        print("\n" + "=" * 60)
        print("处理完成!")
        print(f"总文件数: {total_files}")
        print(f"成功处理: {processed_files}")
        print(f"失败文件: {len(error_files)}")
        print(f"提取的JSON对象总数: {len(all_json_data)}")
        print(f"输出文件: {output_file}")
        
        if error_files:
            print(f"\n失败的文件列表:")
            for error_file in error_files[:10]:  # 只显示前10个
                print(f"  - {error_file}")
            if len(error_files) > 10:
                print(f"  ... 还有 {len(error_files) - 10} 个文件")
        
    except Exception as e:
        print(f"保存输出文件时出错: {e}")

def main():
    """主函数"""
    # 文件路径
    input_directory = "/results-qwen-vl-max-new"
    output_file = "extracted_json_data.json"
    
    print("JSON内容提取工具")
    print("=" * 60)
    print(f"输入目录: {input_directory}")
    print(f"输出文件: {output_file}")
    
    # 检查输入目录是否存在
    if not os.path.exists(input_directory):
        print(f"错误：输入目录不存在 - {input_directory}")
        return
    
    if not os.path.isdir(input_directory):
        print(f"错误：路径不是目录 - {input_directory}")
        return
    
    # 处理目录
    process_directory(input_directory, output_file)

if __name__ == "__main__":
    main()
