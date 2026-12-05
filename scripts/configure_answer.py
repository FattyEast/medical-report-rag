"""Local desktop entry only. The API key is never returned to a browser or log."""
from pathlib import Path
import re
import tkinter as tk
from tkinter import ttk, messagebox

ROOT = Path(__file__).resolve().parents[1]


def main():
    window = tk.Tk()
    window.title('配置财报回答模型 · 仅保存在本机')
    window.geometry('660x420')
    window.minsize(660, 420)
    frame = ttk.Frame(window, padding=24)
    frame.pack(fill='both', expand=True)
    ttk.Label(frame, text='让财报网页通过你的 OpenAI API 生成回答', font=('Microsoft YaHei', 13)).pack(anchor='w')
    ttk.Label(frame, text='密钥仅保存到本项目的 .env；不会出现在网页或上传 GitHub。\n保存不会调用模型。点击网页“生成回答”才会发送问题和财报片段并产生费用。', wraplength=560).pack(anchor='w', pady=12)
    ttk.Label(frame, text='OpenAI API 密钥（输入时隐藏）').pack(anchor='w')
    key = ttk.Entry(frame, show='•', width=75)
    key.pack(fill='x', pady=(4, 10))
    ttk.Label(frame, text='模型名称（可填写账号已开通的、支持结构化输出的模型）').pack(anchor='w')
    model = ttk.Entry(frame, width=75)
    model.insert(0, 'gpt-6.2-sol')
    model.pack(fill='x', pady=4)

    def save():
        secret, name = key.get().strip(), model.get().strip()
        if not secret or re.search(r'\s', secret) or not re.fullmatch(r'[A-Za-z0-9._:-]+', name):
            messagebox.showerror('请检查输入', '请填入无空格的完整密钥和有效模型名称。')
            return
        path = ROOT / '.env'
        old = path.read_text(encoding='utf-8-sig').splitlines() if path.exists() else []
        kept = [line for line in old if line.partition('=')[0].strip() not in ('OPENAI_API_KEY', 'OPENAI_MODEL')]
        path.write_text('\n'.join(kept + ['OPENAI_API_KEY=' + secret, 'OPENAI_MODEL=' + name, '']), encoding='utf-8')
        key.delete(0, 'end')
        messagebox.showinfo('已保存', '已保存在本机，尚未测试账号连接。\n刷新财报网页即可读取，无需重启。\n不要上传 .env 或把密钥截进录屏。')
        window.destroy()

    ttk.Button(frame, text='保存到本机', command=save).pack(anchor='e', pady=16)
    window.mainloop()


if __name__ == '__main__':
    main()
