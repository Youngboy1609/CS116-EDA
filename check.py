import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv('sales_pers.item_chunk_0.csv')

# uniques_values = df['category_l1_id'].unique()
# get_unique = lambda df, column_id: df.iloc[:, column_id].unique()
# get_null = lambda df, column_id: (df.iloc[:, column_id] == "Không xác định").sum()
# uniques_values = [get_unique(df, i) for i in range(3,9)]
# null_values = [get_null(df, i) for i in range(3,9)]
# # for i, unique_value in enumerate(uniques_values):
# #     print(f"Column {df.columns[i+3]}: has {len(unique_value)} unique values")
# #     print(unique_value)
# #     print(f"Column {df.columns[i+3]}: has {null_values[i]} null values")
# #     print(null_values[i])
# #     print("-"*100)

# unique_dict =  {}
# for i, row in df.iterrows():
#     if row['category_l3'] not in unique_dict:
#         unique_dict[row['category_l3']] = row['category_l3_id']
#     else:
#         if unique_dict[row['category_l3']] != row['category_l3_id']:
#             print(f"Duplicate id found")
#             print(f"Key: {row['category_l3']}, Value: {unique_dict[row['category_l3']]}, Given: {row['category_l3_id']}")
#             print("-"*100)

# def plot_distribution(df, column_id):
#     plt.figure(figsize=(10, 5))
#     plt.bar(df[column_id].value_counts().index, df[column_id].value_counts().values)
#     plt.xlabel(column_id)
#     plt.ylabel('Count')
#     plt.title(f'Distribution of {column_id}')
#     plt.show()

# plot_distribution(df, 'category_l3')