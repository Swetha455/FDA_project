# ============================================================================
# MARKETING OPTIMISATION & SALES FORECASTING - EXPLORATORY DATA ANALYSIS
# ============================================================================
#Comprehensive EDA with visualizations for cosmetic product sales
# ============================================================================

# SECTION 0: SETUP AND LIBRARY LOADING
# ============================================================================
# Load required libraries
library(tidyverse)
library(ggplot2)
library(dplyr)
library(reshape2)
library(wordcloud)
library(tm)
library(scales)
library(GGally)
library(corrplot)
library(gridExtra)
library(RColorBrewer)
library(viridis)

# Set working directory (adjust as needed)
setwd("C:/Users/sweth/Downloads")

# Set global ggplot theme
theme_set(theme_minimal(base_size = 12))

# ========================================================================
# SECTION 1: DATA LOADING AND CLEANING
# ========================================================================
cat("\n=== SECTION 1: DATA LOADING AND CLEANING ===\n")
df <- read_csv("ml dataset project-1.csv", show_col_types = FALSE)
cat("Dataset loaded successfully!\n")
cat("Dimensions:", nrow(df), "rows x", ncol(df), "columns\n")
cat("\nDataset structure:\n")
str(df)
cat("\nMissing values before cleaning:\n")
print(colSums(is.na(df)))
df <- df %>%
  filter(!is.na(Name)) %>%
  mutate(Ingredients = ifelse(is.na(Ingredients), "Unknown", Ingredients))
cat("\nMissing values after cleaning:\n")
print(colSums(is.na(df)))
cat("Final dimensions:", nrow(df), "rows x", ncol(df), "columns\n")
df <- df %>%
  mutate(
    Brand = as.factor(Brand),
    Name = as.factor(Name),
    Label = as.factor(Label),
    Year = as.factor(Year)
  )
df <- df %>%
  mutate(
    Combination = as.logical(Combination),
    Dry = as.logical(Dry),
    Normal = as.logical(Normal),
    Oily = as.logical(Oily),
    Sensitive = as.logical(Sensitive)
  )
df <- df %>%
  mutate(sales = number_of_reviews)
cat("\nData cleaning completed!\n")

# ========================================================================
# SECTION 2: DESCRIPTIVE STATISTICS
# ========================================================================
cat("\n=== SECTION 2: DESCRIPTIVE STATISTICS ===\n")
numeric_summary <- df %>%
  select(Rank, price, value_price, number_of_reviews, sales) %>%
  summarise(across(everything(), 
                   list(mean = ~mean(., na.rm = TRUE),
                        sd = ~sd(., na.rm = TRUE),
                        median = ~median(., na.rm = TRUE),
                        min = ~min(., na.rm = TRUE),
                        max = ~max(., na.rm = TRUE)),
                   .names = "{.col}_{.fn}"))
numeric_summary_t <- numeric_summary %>%
  pivot_longer(everything(), names_to = "statistic", values_to = "value") %>%
  separate(statistic, into = c("variable", "stat"), sep = "_(?=[^_]+$)") %>%
  pivot_wider(names_from = stat, values_from = value)
cat("\nNumeric Variables Summary:\n")
print(numeric_summary_t, n = Inf)
cat("\n--- Brand Distribution (Top 15) ---\n")
brand_freq <- df %>% count(Brand, sort = TRUE) %>% head(15)
print(brand_freq)
cat("\n--- Product Label Distribution ---\n")
label_freq <- df %>% count(Label, sort = TRUE)
print(label_freq)
cat("\n--- Year Distribution ---\n")
year_freq <- df %>% count(Year, sort = TRUE)
print(year_freq)
cat("\n--- Skin Type Distribution ---\n")
skin_type_summary <- df %>%
  summarise(
    Combination = sum(Combination, na.rm = TRUE),
    Dry = sum(Dry, na.rm = TRUE),
    Normal = sum(Normal, na.rm = TRUE),
    Oily = sum(Oily, na.rm = TRUE),
    Sensitive = sum(Sensitive, na.rm = TRUE)
  ) %>%
  pivot_longer(everything(), names_to = "Skin_Type", values_to = "Count")
print(skin_type_summary)

# ========================================================================
# SECTION 3: CORRELATION ANALYSIS
# ========================================================================
cat("\n=== SECTION 3: CORRELATION ANALYSIS ===\n")
numeric_cols <- df %>% select(Rank, price, value_price, number_of_reviews, sales)
cor_matrix <- cor(numeric_cols, use = "complete.obs")
cat("\nCorrelation Matrix:\n")
print(round(cor_matrix, 3))
corrplot(cor_matrix, method = "color", type = "upper",
         addCoef.col = "black", tl.col = "black", tl.srt = 45,
         diag = FALSE, title = "Correlation Matrix - Cosmetic Products",
         mar = c(0, 0, 2, 0), number.cex = 0.8)
cat("Correlation matrix plot displayed!\n")

# ========================================================================
# SECTION 4: UNIVARIATE ANALYSIS
# ========================================================================
cat("\n=== SECTION 4: UNIVARIATE ANALYSIS ===\n")
p1 <- ggplot(df, aes(x = sales)) +
  geom_histogram(aes(y = after_stat(density)), bins = 50, fill = "#3498db", alpha = 0.7) +
  geom_density(color = "#e74c3c", linewidth = 1) +
  labs(title = "Distribution of Sales (Number of Reviews)",
       x = "Sales (Number of Reviews)", y = "Density") +
  theme_minimal() +
  theme(plot.title = element_text(hjust = 0.5, face = "bold"))
print(p1)
cat("Sales distribution plot displayed!\n")

p2 <- ggplot(df, aes(x = price)) +
  geom_histogram(aes(y = after_stat(density)), bins = 40, fill = "#2ecc71", alpha = 0.7) +
  geom_density(color = "#e74c3c", linewidth = 1) +
  labs(title = "Distribution of Product Prices",
       x = "Price (£)", y = "Density") +
  theme_minimal() +
  theme(plot.title = element_text(hjust = 0.5, face = "bold"))
print(p2)
cat("Price distribution plot displayed!\n")

p3 <- ggplot(df, aes(x = value_price)) +
  geom_histogram(aes(y = after_stat(density)), bins = 40, fill = "#9b59b6", alpha = 0.7) +
  geom_density(color = "#e74c3c", linewidth = 1) +
  labs(title = "Distribution of Value Prices",
       x = "Value Price (£)", y = "Density") +
  theme_minimal() +
  theme(plot.title = element_text(hjust = 0.5, face = "bold"))
print(p3)
cat("Value price distribution plot displayed!\n")

p4 <- ggplot(df, aes(x = Rank)) +
  geom_histogram(bins = 30, fill = "#f39c12", alpha = 0.7, color = "black") +
  labs(title = "Distribution of Product Ratings",
       x = "Product Rank (Rating)", y = "Frequency") +
  theme_minimal() +
  theme(plot.title = element_text(hjust = 0.5, face = "bold"))
print(p4)
cat("Rank distribution plot displayed!\n")

combined_univariate <- grid.arrange(p1, p2, p3, p4, ncol = 2)
print(combined_univariate)
cat("Combined univariate plot displayed!\n")

# ========================================================================
# SECTION 5: BIVARIATE ANALYSIS
# ========================================================================
cat("\n=== SECTION 5: BIVARIATE ANALYSIS ===\n")
p5 <- ggplot(df, aes(x = price, y = sales)) +
  geom_point(alpha = 0.4, color = "#3498db") +
  geom_smooth(method = "lm", color = "#e74c3c", linewidth = 1.5) +
  labs(title = "Price vs Sales Relationship",
       subtitle = "Linear regression trend line shown in red",
       x = "Price (£)", y = "Sales (Number of Reviews)") +
  theme_minimal() +
  theme(plot.title = element_text(hjust = 0.5, face = "bold"),
        plot.subtitle = element_text(hjust = 0.5))
print(p5)
cat("Price vs sales plot displayed!\n")

price_sales_cor <- cor(df$price, df$sales, use = "complete.obs")
cat(sprintf("Correlation between Price and Sales: %.3f\n", price_sales_cor))

p6 <- ggplot(df, aes(x = Rank, y = sales)) +
  geom_point(alpha = 0.4, color = "#2ecc71") +
  geom_smooth(method = "loess", color = "#e74c3c", linewidth = 1.5) +
  labs(title = "Product Rating vs Sales Relationship",
       subtitle = "LOESS smoothing curve shown in red",
       x = "Product Rank (Rating)", y = "Sales (Number of Reviews)") +
  theme_minimal() +
  theme(plot.title = element_text(hjust = 0.5, face = "bold"),
        plot.subtitle = element_text(hjust = 0.5))
print(p6)
cat("Rank vs sales plot displayed!\n")

p7 <- ggplot(df, aes(x = price, y = value_price)) +
  geom_point(alpha = 0.4, color = "#9b59b6") +
  geom_abline(intercept = 0, slope = 1, color = "#e74c3c", linetype = "dashed", linewidth = 1) +
  labs(title = "Value Price vs Actual Price",
       subtitle = "Dashed line represents equal pricing (y=x)",
       x = "Actual Price (£)", y = "Value Price (£)") +
  theme_minimal() +
  theme(plot.title = element_text(hjust = 0.5, face = "bold"),
        plot.subtitle = element_text(hjust = 0.5))
print(p7)
cat("Value price vs price plot displayed!\n")

# ========================================================================
# SECTION 6: BRAND & CATEGORY INSIGHTS
# ========================================================================
cat("\n=== SECTION 6: BRAND & CATEGORY INSIGHTS ===\n")
top_brands_sales <- df %>%
  group_by(Brand) %>%
  summarise(total_sales = sum(sales, na.rm = TRUE),
            avg_sales = mean(sales, na.rm = TRUE),
            product_count = n()) %>%
  arrange(desc(total_sales)) %>%
  head(10)
cat("\nTop 10 Brands by Total Sales:\n")
print(top_brands_sales)
p8 <- ggplot(top_brands_sales, aes(x = reorder(Brand, total_sales), y = total_sales)) +
  geom_col(fill = "#3498db", alpha = 0.8) +
  coord_flip() +
  labs(title = "Top 10 Brands by Total Sales",
       x = "Brand", y = "Total Sales (Number of Reviews)") +
  theme_minimal() +
  theme(plot.title = element_text(hjust = 0.5, face = "bold")) +
  scale_y_continuous(labels = scales::comma)
print(p8)
cat("Sales by brand plot displayed!\n")

top_brands_avg <- df %>%
  group_by(Brand) %>%
  summarise(avg_sales = mean(sales, na.rm = TRUE),
            product_count = n()) %>%
  filter(product_count >= 5) %>%
  arrange(desc(avg_sales)) %>%
  head(10)
p9 <- ggplot(top_brands_avg, aes(x = reorder(Brand, avg_sales), y = avg_sales)) +
  geom_col(fill = "#2ecc71", alpha = 0.8) +
  coord_flip() +
  labs(title = "Top 10 Brands by Average Sales per Product",
       subtitle = "(Brands with at least 5 products)",
       x = "Brand", y = "Average Sales per Product") +
  theme_minimal() +
  theme(plot.title = element_text(hjust = 0.5, face = "bold"), plot.subtitle = element_text(hjust = 0.5))
print(p9)
cat("Average sales by brand plot displayed!\n")

sales_by_year <- df %>%
  group_by(Year) %>%
  summarise(total_sales = sum(sales, na.rm = TRUE),
            avg_sales = mean(sales, na.rm = TRUE),
            product_count = n())
cat("\nSales by Year:\n")
print(sales_by_year)
p10 <- ggplot(sales_by_year, aes(x = Year, y = total_sales, group = 1)) +
  geom_line(color = "#e74c3c", linewidth = 1.5) +
  geom_point(color = "#e74c3c", size = 3) +
  labs(title = "Total Sales Trend by Year",
       x = "Year", y = "Total Sales (Number of Reviews)") +
  theme_minimal() +
  theme(plot.title = element_text(hjust = 0.5, face = "bold"),
        axis.text.x = element_text(angle = 45, hjust = 1)) +
  scale_y_continuous(labels = scales::comma)
print(p10)
cat("Sales by year plot displayed!\n")

skin_type_sales <- df %>%
  summarise(
    Combination = sum(sales[Combination == TRUE], na.rm = TRUE),
    Dry = sum(sales[Dry == TRUE], na.rm = TRUE),
    Normal = sum(sales[Normal == TRUE], na.rm = TRUE),
    Oily = sum(sales[Oily == TRUE], na.rm = TRUE),
    Sensitive = sum(sales[Sensitive == TRUE], na.rm = TRUE)
  ) %>%
  pivot_longer(everything(), names_to = "Skin_Type", values_to = "Total_Sales")
cat("\nSales by Skin Type:\n")
print(skin_type_sales)
p11 <- ggplot(skin_type_sales, aes(x = reorder(Skin_Type, Total_Sales), y = Total_Sales, fill = Skin_Type)) +
  geom_col(alpha = 0.8) +
  coord_flip() +
  labs(title = "Total Sales by Skin Type", x = "Skin Type", y = "Total Sales (Number of Reviews)") +
  theme_minimal() +
  theme(plot.title = element_text(hjust = 0.5, face = "bold"), legend.position = "none") +
  scale_fill_viridis_d() +
  scale_y_continuous(labels = scales::comma)
print(p11)
cat("Sales by skin type plot displayed!\n")

# ========================================================================
# SECTION 7: INGREDIENT TEXT ANALYSIS
# ========================================================================
cat("\n=== SECTION 7: INGREDIENT TEXT ANALYSIS ===\n")

# Step 1: Safely extract, sanitize, and collapse ingredient strings
ingredient_vec <- df %>%
  filter(Ingredients != "Unknown") %>%
  pull(Ingredients)

# Convert to character and clean encoding
ingredient_vec <- as.character(ingredient_vec)
ingredient_vec <- iconv(ingredient_vec, from = "", to = "UTF-8", sub = "byte")
ingredient_vec <- gsub("[^[:print:]]", "", ingredient_vec)

# Collapse all ingredients into one large string
all_ingredients <- paste(ingredient_vec, collapse = ", ")

# Step 2: Tokenize and clean ingredient list
ingredient_list <- tolower(all_ingredients) %>%
  str_split(", ") %>%
  unlist() %>%
  str_trim() %>%
  str_replace_all("[()]", "") %>%
  str_replace_all("\\s+", " ")

# Step 3: Build frequency table, show most common ingredients
ingredient_freq <- as.data.frame(table(ingredient_list)) %>%
  arrange(desc(Freq)) %>%
  rename(Ingredient = ingredient_list, Frequency = Freq) %>%
  filter(Frequency > 10)

cat("\nTop 20 Most Frequent Ingredients:\n")
print(head(ingredient_freq, 20))

# Step 4: Plot word cloud
wordcloud(
  words = ingredient_freq$Ingredient,
  freq = ingredient_freq$Frequency,
  min.freq = min(20, min(ingredient_freq$Frequency, na.rm = TRUE)),
  max.words = 100,
  random.order = FALSE,
  rot.per = 0.35,
  colors = brewer.pal(8, "Dark2"),
  scale = c(4, 0.5)
)
title("Most Common Ingredients in Cosmetic Products", cex.main = 1.5)
cat("Ingredient word cloud displayed!\n")

# Step 5: Bar chart of top 15 ingredients
top_ingredients <- head(ingredient_freq, 15)
p12 <- ggplot(top_ingredients, aes(x = reorder(Ingredient, Frequency), y = Frequency)) +
  geom_col(fill = "#9b59b6", alpha = 0.8) +
  coord_flip() +
  labs(title = "Top 15 Most Frequent Ingredients",
       x = "Ingredient",
       y = "Frequency") +
  theme_minimal() +
  theme(plot.title = element_text(hjust = 0.5, face = "bold"))
print(p12)
cat("Top ingredients bar chart displayed!\n")

# ========================================================================
# SECTION 8: PRICE TIER ANALYSIS
# ========================================================================
cat("\n=== SECTION 8: PRICE TIER ANALYSIS ===\n")
df <- df %>%
  mutate(price_tier = case_when(
    price < 15 ~ "Low (< £15)",
    price >= 15 & price <= 35 ~ "Medium (£15-£35)",
    price > 35 ~ "High (> £35)"
  )) %>%
  mutate(price_tier = factor(price_tier, levels = c("Low (< £15)", "Medium (£15-£35)", "High (> £35)")))
price_tier_analysis <- df %>%
  group_by(price_tier) %>%
  summarise(
    avg_sales = mean(sales, na.rm = TRUE),
    total_sales = sum(sales, na.rm = TRUE),
    product_count = n(),
    avg_price = mean(price, na.rm = TRUE),
    avg_rank = mean(Rank, na.rm = TRUE)
  )
cat("\nPrice Tier Analysis:\n")
print(price_tier_analysis)
p13 <- ggplot(price_tier_analysis, aes(x = price_tier, y = avg_sales, fill = price_tier)) +
  geom_col(alpha = 0.8) +
  labs(title = "Average Sales by Price Tier",
       subtitle = "Mid-tier products show different sales patterns",
       x = "Price Tier", y = "Average Sales per Product") +
  theme_minimal() +
  theme(plot.title = element_text(hjust = 0.5, face = "bold"), plot.subtitle = element_text(hjust = 0.5), legend.position = "none") +
  scale_fill_manual(values = c("#2ecc71", "#f39c12", "#e74c3c"))
print(p13)
cat("Sales by price tier plot displayed!\n")

p14 <- ggplot(price_tier_analysis, aes(x = price_tier, y = product_count, fill = price_tier)) +
  geom_col(alpha = 0.8) +
  labs(title = "Product Distribution by Price Tier", x = "Price Tier", y = "Number of Products") +
  theme_minimal() +
  theme(plot.title = element_text(hjust = 0.5, face = "bold"), legend.position = "none") +
  scale_fill_manual(values = c("#2ecc71", "#f39c12", "#e74c3c"))
print(p14)
cat("Product count by price tier plot displayed!\n")

# ========================================================================
# SECTION 9: PAIRWISE RELATIONSHIPS
# ========================================================================
cat("\n=== SECTION 9: PAIRWISE RELATIONSHIPS ===\n")
pairwise_data <- df %>%
  select(price, value_price, Rank, sales) %>%
  filter(complete.cases(.))
p15 <- ggpairs(pairwise_data,
               title = "Pairwise Relationships - Key Numeric Variables",
               upper = list(continuous = wrap("cor", size = 4)),
               lower = list(continuous = wrap("points", alpha = 0.3, size = 0.5)),
               diag = list(continuous = wrap("barDiag", bins = 30))) +
  theme_minimal() +
  theme(plot.title = element_text(hjust = 0.5, face = "bold"))
print(p15)
cat("Pairwise plot displayed!\n")

p16 <- ggplot(df, aes(x = price, y = sales, color = price_tier)) +
  geom_point(alpha = 0.5) +
  geom_smooth(method = "lm", se = TRUE) +
  facet_wrap(~price_tier, scales = "free") +
  labs(title = "Price vs Sales Relationship by Price Tier", x = "Price (£)", y = "Sales (Number of Reviews)") +
  theme_minimal() +
  theme(plot.title = element_text(hjust = 0.5, face = "bold"), legend.position = "none") +
  scale_color_manual(values = c("#2ecc71", "#f39c12", "#e74c3c"))
print(p16)
cat("Faceted price vs sales plot displayed!\n")

# ========================================================================
# SECTION 10: ADDITIONAL INSIGHTS & SUMMARY
# ========================================================================
cat("\n=== SECTION 10: ADDITIONAL INSIGHTS ===\n")
skin_type_correlation <- df %>%
  summarise(
    Combination = cor(as.numeric(Combination), sales, use = "complete.obs"),
    Dry = cor(as.numeric(Dry), sales, use = "complete.obs"),
    Normal = cor(as.numeric(Normal), sales, use = "complete.obs"),
    Oily = cor(as.numeric(Oily), sales, use = "complete.obs"),
    Sensitive = cor(as.numeric(Sensitive), sales, use = "complete.obs")
  ) %>%
  pivot_longer(everything(), names_to = "Skin_Type", values_to = "Correlation")
cat("\nCorrelation between Skin Types and Sales:\n")
print(skin_type_correlation)
p17 <- ggplot(skin_type_correlation, aes(x = reorder(Skin_Type, Correlation), y = Correlation, fill = Correlation > 0)) +
  geom_col(alpha = 0.8) +
  coord_flip() +
  labs(title = "Correlation: Skin Type with Sales", x = "Skin Type", y = "Correlation Coefficient") +
  theme_minimal() +
  theme(plot.title = element_text(hjust = 0.5, face = "bold"), legend.position = "none") +
  scale_fill_manual(values = c("#e74c3c", "#2ecc71"))
print(p17)
cat("Skin type correlation plot displayed!\n")

p18 <- ggplot(df, aes(x = price_tier, y = sales, fill = price_tier)) +
  geom_boxplot(alpha = 0.7, outlier.alpha = 0.3) +
  scale_y_log10(labels = scales::comma) +
  labs(title = "Sales Distribution by Price Tier", subtitle = "Y-axis on log scale for better visualization", x = "Price Tier", y = "Sales (Log Scale)") +
  theme_minimal() +
  theme(plot.title = element_text(hjust = 0.5, face = "bold"), plot.subtitle = element_text(hjust = 0.5), legend.position = "none") +
  scale_fill_manual(values = c("#2ecc71", "#f39c12", "#e74c3c"))
print(p18)
cat("Sales boxplot by tier displayed!\n")

brand_year_sales <- df %>%
  group_by(Brand, Year) %>%
  summarise(avg_sales = mean(sales, na.rm = TRUE), .groups = "drop") %>%
  filter(Brand %in% top_brands_sales$Brand[1:10])
p19 <- ggplot(brand_year_sales, aes(x = Year, y = Brand, fill = avg_sales)) +
  geom_tile(color = "white") +
  scale_fill_viridis_c(option = "plasma", labels = scales::comma) +
  labs(title = "Average Sales Heatmap: Top 10 Brands by Year", x = "Year", y = "Brand", fill = "Avg Sales") +
  theme_minimal() +
  theme(plot.title = element_text(hjust = 0.5, face = "bold"), axis.text.x = element_text(angle = 45, hjust = 1))
print(p19)
cat("Brand-year heatmap displayed!\n")

cat("\n=== EDA COMPLETE! ===\n")
cat("\n🎉 EDA SCRIPT EXECUTION COMPLETED SUCCESSFULLY!\n")
cat("=" , rep("=", 75), "\n", sep = "")
