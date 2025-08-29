library(rvest)
library(tm)
library(textclean)
library(textstem)
library(tokenizers)
library(hunspell)
library(topicmodels)
library(tidyverse)
library(reshape2)
library(wordcloud)

# Web Scraping and Preprocessing (unchanged)
urls <- c(
  "https://en.prothomalo.com/environment/pollution/3jftfy1ism",
  "https://en.prothomalo.com/lifestyle/health/w4juuagr9f",
  "https://en.prothomalo.com/environment/pollution/s4v7rohi4u",
  "https://en.prothomalo.com/environment/pollution/k4pw4lj8td",
  "https://en.prothomalo.com/environment/su6ewuciq8",
  "https://en.prothomalo.com/opinion/op-ed/5k5qn4eimm"
)

raw_results <- data.frame(link = urls, raw_data = "", stringsAsFactors = FALSE)
processed_results <- data.frame(link = urls, processed_data = "", stringsAsFactors = FALSE)

stop_words <- unique(c(stopwords("en"), "will", "also", "can", "per", "say", "tell"))

custom_dict <- c("dhaka", "mymensingh", "rajshahi", "rangpur", "gazipur", "sylhet", 
                 "prothom", "alo", "dncc", "bapa", "iqair", "kamruzzaman", "bhaban")

temp_dict_file <- tempfile(fileext = ".dic")
writeLines(custom_dict, temp_dict_file)

dict <- dictionary("en_US", add_words = custom_dict)

for(i in seq_along(urls)) {
  page <- read_html(urls[i])
  
  title <- html_text(html_node(page, "h1, .title, .story-title"), trim = TRUE)
  body <- paste(html_text(html_nodes(page, ".story-content p, #container p, article p")), collapse = " ")
  raw_text <- paste(title, body, collapse = " ")
  
  raw_results$raw_data[i] <- raw_text
  
  clean_text <- replace_non_ascii(raw_text)
  clean_text <- replace_emoji(clean_text)
  clean_text <- replace_contraction(clean_text)
  clean_text <- tolower(clean_text)
  clean_text <- gsub("http\\S+|www\\S+|\\S+@\\S+", " ", clean_text)
  clean_text <- gsub("[^a-z\\s]", " ", clean_text)
  clean_text <- removeNumbers(clean_text)
  clean_text <- stripWhitespace(clean_text)
  
  tokens <- tokenize_words(clean_text)[[1]]
  misspelled <- hunspell_find(tokens, dict = dict)
  if (length(misspelled[[1]]) > 0) {
    suggestions <- hunspell_suggest(misspelled[[1]], dict = dict)
    for (j in seq_along(misspelled[[1]])) {
      if (length(suggestions[[j]]) > 0) {
        tokens[tokens == misspelled[[1]][j]] <- suggestions[[j]][1]
      }
    }
  }
  
  tokens <- tokens[!tokens %in% stop_words]
  tokens <- lemmatize_words(tokens)
  
  processed_results$processed_data[i] <- paste(tokens, collapse = " ")
}

if (file.exists(temp_dict_file)) {
  unlink(temp_dict_file)
}

write.csv(raw_results, "unprocessed_data.csv", row.names = FALSE)
write.csv(processed_results, "processed_data.csv", row.names = FALSE)
print("Scraping and NLP preprocessing done.")


# Step 1: Load preprocessed data and create corpus
processed_data <- read.csv("processed_data.csv", stringsAsFactors = FALSE)
corpus <- VCorpus(VectorSource(processed_data$processed_data))

# Generate Word Cloud (optional)
tdm <- TermDocumentMatrix(corpus)
m <- as.matrix(tdm)
v <- sort(rowSums(m), decreasing = TRUE)
words <- names(v)
if (length(v) == 0) stop("No terms in TDM. Check preprocessing.")
png("wordcloud.png", width = 800, height = 600, bg = "white")
wordcloud(words = words, freq = v, min.freq = 1, max.words = 100,
          random.order = FALSE, colors = brewer.pal(8, "Dark2"),
          scale = c(4, 0.5), rot.per = 0.35)
dev.off()

# Step 2: Create Document-Term Matrix (DTM)
dtm <- DocumentTermMatrix(corpus, control = list(
  weighting = weightTf,
  removePunctuation = FALSE,
  removeNumbers = FALSE,
  stopwords = FALSE
))
row_totals <- apply(dtm, 1, sum)
dtm <- dtm[row_totals > 0, ]
if (nrow(dtm) == 0) stop("Error: DTM is empty. Check the input data or preprocessing steps.")

# Step 3: Topic Modeling with LDA
k <- 6
lda_model <- LDA(dtm, k = k, method = "Gibbs", control = list(seed = 1234, iter = 1000))

# Step 4: Extract top 10 terms per topic
top_n <- 10
terms <- terms(lda_model, top_n)
terms_df <- as.data.frame(terms)
colnames(terms_df) <- paste0("Topic_", 1:k)
write.csv(terms_df, "topic_words.csv", row.names = FALSE)

# Step 5: Calculate topic-term probabilities (beta)
beta <- posterior(lda_model)$terms
top_terms_beta <- lapply(1:k, function(i) {
  top_words <- terms(lda_model, top_n)[i, ]
  data.frame(
    Topic = paste0("Topic_", i),
    Word = top_words,
    Beta = beta[i, match(top_words, colnames(beta))]
  )
})
top_terms_beta_df <- do.call(rbind, top_terms_beta)

# Step 6: Topic proportions per document
topic_proportions <- posterior(lda_model)$topics
topic_proportions_df <- as.data.frame(topic_proportions)
topic_proportions_df$link <- processed_data$link[row_totals > 0]
colnames(topic_proportions_df) <- c(paste0("Topic_", 1:k), "link")
write.csv(topic_proportions_df, "topic_proportions.csv", row.names = FALSE)

# Step 7: Interpret with Named Topics
cat("\nTop 10 words per topic:\n")
print(terms_df)

cat("\nTopic proportions for each document:\n")
print(topic_proportions_df)

dominant_topic <- apply(topic_proportions, 1, which.max)

# Define topic labels based on top words (customize as needed)
topic_labels <- c(
  "Air_Purifiers_Dhaka",      
  "Indoor_Air_Quality",       
  "Regional_Pollution",       
  "Dhaka_Pollution_Reports",  
  "Long_Term_Air_Trends",     
  "Dhaka_Air_Rankings"        
)
dominant_topic_df <- data.frame(
  link = processed_data$link[row_totals > 0],
  dominant_topic = topic_labels[dominant_topic]
)
write.csv(dominant_topic_df, "dominant_topics.csv", row.names = FALSE)

cat("\nDominant topic for each document:\n")
print(dominant_topic_df)

# Step 8: Visualization - Bar Chart for Top 10 Words per Topic
p_words <- ggplot(top_terms_beta_df, aes(x = reorder(Word, Beta), y = Beta, fill = Topic)) +
  geom_bar(stat = "identity") +
  facet_wrap(~ Topic, scales = "free", ncol = 3) +
  coord_flip() +
  theme_minimal() +
  labs(title = "Top 10 Words per Topic", x = "Word", y = "Probability (Beta)") +
  scale_fill_manual(values = c("#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#66a61e", "#e6ab02"),
                    labels = topic_labels) + 
  theme(
    legend.position = "bottom",
    legend.title = element_blank(),
    axis.text.x = element_text(angle = 45, hjust = 1),
    panel.background = element_rect(fill = "white", colour = "black"),
    plot.background = element_rect(fill = "white", colour = "white"),
    strip.background = element_rect(fill = "white", colour = "black"),
    panel.grid = element_line(colour = "gray90")
  )

ggsave("top_words_per_topic.png", plot = p_words, width = 10, height = 8, dpi = 300, bg = "white")

# Step 9: Visualization - Stacked Bar Chart for Topic Proportions
topic_proportions_melt <- melt(topic_proportions_df, id.vars = "link", 
                               variable.name = "Topic", value.name = "Proportion")
topic_proportions_melt$Topic <- factor(topic_proportions_melt$Topic, 
                                       levels = paste0("Topic_", 1:k), 
                                       labels = topic_labels)
topic_proportions_melt$link <- gsub("https://en.prothomalo.com/", "", topic_proportions_melt$link)
p_proportions <- ggplot(topic_proportions_melt, aes(x = link, y = Proportion, fill = Topic)) +
  geom_bar(stat = "identity") +
  theme_minimal() +
  labs(title = "Topic Proportions by Document", x = "Document (URL)", y = "Proportion") +
  scale_fill_manual(values = c("#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#66a61e", "#e6ab02")) +
  theme(
    axis.text.x = element_text(angle = 45, hjust = 1),
    panel.background = element_rect(fill = "white", colour = "black"),
    plot.background = element_rect(fill = "white", colour = "white"),
    strip.background = element_rect(fill = "white", colour = "black")
  )

ggsave("topic_proportions.png", plot = p_proportions, width = 12, height = 6, dpi = 300, bg = "white")

cat("\nTopic modeling completed. Visualizations saved to 'wordcloud.png', 'top_words_per_topic.png', and 'topic_proportions.png'.\n")
