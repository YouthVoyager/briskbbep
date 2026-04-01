use regex::Regex;
use rustc_hash::FxHashMap;
use std::{collections::HashMap, vec};

use crate::SPLIT_REGEX;

pub struct Trainer {
    //字符级,仅需 u8
    pub vocab: Vec<Vec<u8>>,
    //不使用标准库以提升性能
    pub merges: FxHashMap<(u32, u32), u32>,
    pub vocab_size: u32,
}

impl Trainer {
    pub fn new(vocab_size: u32) -> Self {
        let mut vocab: Vec<Vec<u8>> = Vec::with_capacity(vocab_size as usize);
        for b in 0..=255 {
            vocab.push(vec![b]);
        }
        Self {
            vocab,
            merges: FxHashMap::default(),
            vocab_size,
        }
    }
    fn merge(&mut self, words: HashMap<Vec<u8>, usize>) {
        //转为 Vec,提高顺序遍历的性能
        let mut words: Vec<(Vec<u32>, usize)> = words
            .into_iter()
            .map(|a| {
                let ids: Vec<u32> = a.0.into_iter().map(|b| b as u32).collect();
                (ids, a.1)
            })
            .collect();
        let mut statistical_table: FxHashMap<(u32, u32), usize> = FxHashMap::default();
        while self.vocab.len() < self.vocab_size as usize {
            for (ids, n) in &words {
                for i in 0..ids.len().saturating_sub(1) {
                    *statistical_table.entry((ids[i], ids[i + 1])).or_insert(0) += *n;
                }
            }
            if statistical_table.is_empty() {
                break; // 没有可以合并的 Pair 了，提前结束训练
            }
            let (&(id1, id2), &n) = statistical_table
                .iter()
                .max_by(|((id1, id2), n), ((m_id1, m_id2), m_n)| {
                    n.cmp(m_n)
                        .then_with(|| m_id1.cmp(id1))
                        .then_with(|| m_id2.cmp(id2))
                })
                .unwrap();
            if n < 2 {
                break;
            }
            let new_id = self.vocab.len();
            let mut new_pair = self.vocab[id1 as usize].clone();
            new_pair.extend_from_slice(&self.vocab[id2 as usize]);
            self.vocab.push(new_pair);
            self.merges.insert((id1, id2), new_id as u32);
            words = words
                .into_iter()
                .map(|(ids, n)| {
                    //预分配,减少扩容
                    let mut new_ids = Vec::with_capacity(ids.len());
                    let mut t = 0;
                    while t < ids.len() {
                        // 确保 t+1 不越界，且刚好匹配到了要合并的 (id1, id2)
                        if t < ids.len() - 1 && ids[t] == id1 && ids[t + 1] == id2 {
                            new_ids.push(new_id as u32); // 塞入融合后的新 Token
                            t += 2; // 一次性跳过被合并的两个旧 Token
                        } else {
                            new_ids.push(ids[t]); // 没匹配上，原样保留当前 Token
                            t += 1; // 步进一格
                        }
                    }
                    (new_ids, n)
                })
                .collect();
            statistical_table.clear();
        }
    }
}
pub fn pretokenize(text: &str) -> HashMap<Vec<u8>, usize> {
    let rex = SPLIT_REGEX.get_or_init(|| {
        // 强烈建议加上 .expect()，因为如果正则语法写错，程序应该在初始化时立刻崩溃（Fail Fast）
        Regex::new(r"\p{L}+|\p{N}+|[^\p{L}\p{N}\s]+|\s+")
            .expect("Failed to compile pre-tokenization regex")
    });
    let mut res = HashMap::new();
    for s in rex.find_iter(text) {
        let word = Vec::from(s.as_str());
        *res.entry(word).or_insert(0) += 1;
    }
    res
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bbep_trainer_new() {
        // 测试初始化是否正确，词表是否正确塞入了 0~255 的基础字节
        let vocab_size = 5000;
        let trainer = Trainer::new(vocab_size);

        assert_eq!(trainer.vocab.len(), 256);
        assert_eq!(trainer.vocab[0], vec![0]);
        assert_eq!(trainer.vocab[255], vec![255]);
        assert_eq!(trainer.vocab_size, vocab_size);
        assert!(trainer.merges.is_empty());
    }

    #[test]
    fn test_pretokenize_english() {
        // 测试纯英文、数字以及半角符号
        let text = "Hello world! Hello 123.";
        let res = pretokenize(text);

        // 正则 \p{L}+|\p{N}+|[^\p{L}\p{N}\s]+|\s+ 会将其拆分为:
        // "Hello", " ", "world", "!", " ", "Hello", " ", "123", "."
        assert_eq!(res.get("Hello".as_bytes()), Some(&2));
        assert_eq!(res.get(" ".as_bytes()), Some(&3));
        assert_eq!(res.get("world".as_bytes()), Some(&1));
        assert_eq!(res.get("!".as_bytes()), Some(&1));
        assert_eq!(res.get("123".as_bytes()), Some(&1));
        assert_eq!(res.get(".".as_bytes()), Some(&1));
    }

    #[test]
    fn test_pretokenize_chinese() {
        // 测试纯中文及全角标点符号
        // \p{L} 可以完美匹配中文字符（CJK统一表意文字）
        let text = "你好，世界！你好";
        let res = pretokenize(text);

        // 预期拆分: "你好", "，", "世界", "！", "你好"
        assert_eq!(res.get("你好".as_bytes()), Some(&2));
        assert_eq!(res.get("世界".as_bytes()), Some(&1));
        assert_eq!(res.get("，".as_bytes()), Some(&1)); // 全角逗号
        assert_eq!(res.get("！".as_bytes()), Some(&1)); // 全角叹号
    }
    #[test]
    fn test_pretokenize_mixed() {
        // 测试中英混合、数字及符号的高级场景
        let text = "AI 模型: GPT-4 训练 params=100";
        let res = pretokenize(text);

        // 预期拆分:
        // "AI", " ", "模型", ":", " ", "GPT", "-", "4", " ", "训练", " ", "params", "=", "100"
        assert_eq!(res.get("AI".as_bytes()), Some(&1));
        assert_eq!(res.get(" ".as_bytes()), Some(&4)); // 修正：实际上是 4 个空格
        assert_eq!(res.get("模型".as_bytes()), Some(&1));
        assert_eq!(res.get(":".as_bytes()), Some(&1));
        assert_eq!(res.get("GPT".as_bytes()), Some(&1));
        assert_eq!(res.get("-".as_bytes()), Some(&1));
        assert_eq!(res.get("4".as_bytes()), Some(&1));
        assert_eq!(res.get("训练".as_bytes()), Some(&1));
        assert_eq!(res.get("params".as_bytes()), Some(&1));
        assert_eq!(res.get("=".as_bytes()), Some(&1));
        assert_eq!(res.get("100".as_bytes()), Some(&1));
    }

    #[test]
    fn test_pretokenize_consecutive_punctuation() {
        // 测试连续的特殊符号能否被正确捕获在一起
        let text = "Wait... what???";
        let res = pretokenize(text);

        // 正则 [^\p{L}\p{N}\s]+ 会把连续的符号算作一个整体（取决于正则的贪婪匹配）
        assert_eq!(res.get("Wait".as_bytes()), Some(&1));
        assert_eq!(res.get("...".as_bytes()), Some(&1));
        assert_eq!(res.get(" ".as_bytes()), Some(&1));
        assert_eq!(res.get("what".as_bytes()), Some(&1));
        assert_eq!(res.get("???".as_bytes()), Some(&1));
    }
    #[test]
    fn test_merge_logic() {
        // 1. 初始化 Trainer，允许增加 2 个新 Token (256 + 2 = 258)
        let mut trainer = Trainer::new(258);

        // 2. 构造测试数据
        // 单词 "aab" 的 ASCII 码是 [97, 97, 98]
        // 单词 "ab" 的 ASCII 码是 [97, 98]
        let mut mock_words = HashMap::new();
        mock_words.insert(vec![97, 97, 98], 10);
        mock_words.insert(vec![97, 98], 5);

        // 3. 执行核心合并逻辑
        trainer.merge(mock_words);

        // 4. 断言验证
        // 验证 1: 词表大小是否精准达到了预期？
        assert_eq!(trainer.vocab.len(), 258);

        // 验证 2: 第一次合并是否符合预期？
        // (97, 98) 频次为 15，应该是第一次被合并的，分配的 ID 必须是 256
        assert_eq!(trainer.merges.get(&(97, 98)), Some(&256));
        // 新词表位置 256 对应的字节必须是 "ab" 的字节
        assert_eq!(trainer.vocab[256], vec![97, 98]);

        // 验证 3: 第二次合并是否符合预期？
        // 工作区替换后，剩下的最高频对是 (97, 256)，频次 10，分配 ID 257
        assert_eq!(trainer.merges.get(&(97, 256)), Some(&257));
        // 新词表位置 257 对应的字节必须是 "aab" 的字节
        assert_eq!(trainer.vocab[257], vec![97, 97, 98]);
    }

    #[test]
    fn test_merge_early_stop() {
        // 测试当没有足够的 Pair 可以合并时，是否能安全提前退出
        let mut trainer = Trainer::new(300); // 期望合并到 300
        let mut mock_words = HashMap::new();
        // 给一个极短的，无法合并出新东西的数据
        mock_words.insert(vec![97], 100); 

        trainer.merge(mock_words);

        // 虽然期望达到 300，但因为没有 Pair 可以合并，程序应该在 256 安全退出
        assert_eq!(trainer.vocab.len(), 256);
        assert!(trainer.merges.is_empty());
    }
}
