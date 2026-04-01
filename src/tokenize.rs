use regex::Regex;
use rustc_hash::FxHashMap;

use crate::SPLIT_REGEX;
pub struct Tokenizer {
    //字符级,仅需 u8
    pub vocab: Vec<Vec<u8>>,
    //不使用标准库以提升性能
    pub merges: FxHashMap<(u32, u32), u32>,
    pub vocab_size: u32,
}
impl Tokenizer {
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let rex = SPLIT_REGEX.get_or_init(|| {
            // 强烈建议加上 .expect()，因为如果正则语法写错，程序应该在初始化时立刻崩溃（Fail Fast）
            Regex::new(r"\p{L}+|\p{N}+|[^\p{L}\p{N}\s]+|\s+")
                .expect("Failed to compile pre-tokenization regex")
        });
        let mut words: Vec<Vec<u32>> = rex
            .find_iter(text)
            .map(|s| s.as_str().bytes().map(|b| b as u32).collect())
            .collect();
        words = words
            .into_iter()
            .map(|mut word| {
                //把 word 的所有可替换的 token_id 对全部替换,每次循环替换一个
                loop {
                    let mut target = None;
                    //寻找将要被替换的 token_id 对
                    for i in 0..word.len().saturating_sub(1) {
                        if let Some(&value) = self.merges.get(&(word[i], word[i + 1])) {
                            target = match target {
                                Some(((_a, _b), n)) => {
                                    if value < n {
                                        Some(((word[i], word[i + 1]), value))
                                    } else {
                                        target
                                    }
                                }
                                None => Some(((word[i], word[i + 1]), value)),
                            };
                        }
                    }
                    //替换 id
                    if let Some(((id1, id2), id_new)) = target {
                        let mut t = 0;
                        let mut new_word = vec![];
                        while t < word.len() {
                            if word[t] == id1 && t + 1 < word.len() && word[t + 1] == id2 {
                                new_word.push(id_new);
                                t += 2;
                            } else {
                                new_word.push(word[t]);
                                t += 1;
                            }
                        }
                        word = new_word
                    } else {
                        //所有的 id 对都被替换完成
                        break;
                    }
                }
                word
            })
            .collect();
        //预分配内存避免多次扩容
        let total_size: usize = words.iter().map(|v| v.len()).sum();

        let mut flattened = Vec::with_capacity(total_size);
        for inner in words {
            flattened.extend(inner);
        }
        flattened
    }
    pub fn decode(&self, ids: &[u32]) -> String {
        let final_string = ids
            .iter()
            .flat_map(|&id| &self.vocab[id as usize])
            .cloned() // 如果 vocab 存储的是 u8，需要 clone 出值
            .collect::<Vec<u8>>();

        let result = String::from_utf8_lossy(&final_string);
        result.into_owned()
    }
}
