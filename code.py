import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# 1. Load data from the new CSV dataset
df = pd.read_csv('mobile_phone_screen_time_dataset.csv')

# 2. Select the specific columns requested
columns_to_use = [
    'Age', 
    'Gender', 
    'Daily_Screen_Time_Hours', 
    'Social_Media_Usage_Hours', 
    'Sleep_Hours', 
    'App_Notifications_Received', 
    'Screen_Unlocks_Per_Day', 
    'Weekday_Screen_Time_Hours', 
    'Weekend_Screen_Time_Hours'
]

# Filter the dataframe to only include these columns
df = df[columns_to_use]

# Use numpy to categorize users into 'High' or 'Low' daily screen time usage
mean_screen_time = np.mean(df['Daily_Screen_Time_Hours'])
df['Usage_Category'] = np.where(df['Daily_Screen_Time_Hours'] > mean_screen_time, 'High', 'Low')

print("--- Mobile Phone Screen Time Dataset Snapshot ---")
print(df.head())

# 3. Visualizations using Matplotlib
plt.style.use('ggplot')

# %%
# Figure 1: Average Daily Screen Time by Gender (Bar Chart)
# Groups the data by gender and calculates the average screen time
avg_screen_by_gender = df.groupby('Gender')['Daily_Screen_Time_Hours'].mean()

plt.figure(figsize=(8, 5))
avg_screen_by_gender.plot(kind='bar', color=['skyblue', 'lightcoral', 'lightgreen'])
plt.title('Average Daily Screen Time by Gender')
plt.xlabel('Gender')
plt.ylabel('Average Daily Screen Time (Hours)')
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()
# %%
# Figure 2: Hexagonal Binning - App Notifications vs Screen Unlocks Per Day
# Shows the relationship using hexagonal bins with density gradients
plt.figure(figsize=(12, 7))
hexbin = plt.hexbin(df['App_Notifications_Received'], df['Screen_Unlocks_Per_Day'], 
                    gridsize=25, cmap='YlOrRd', mincnt=1, edgecolors='face', linewidths=0.2)
plt.title('App Notifications vs Screen Unlocks Per Day', fontsize=16, fontweight='bold', pad=20)
plt.xlabel('App Notifications Received', fontsize=13, fontweight='bold')
plt.ylabel('Screen Unlocks Per Day', fontsize=13, fontweight='bold')
cbar = plt.colorbar(hexbin, label='Frequency')
cbar.set_label('Frequency', fontsize=11, fontweight='bold')
plt.tick_params(labelsize=11)
plt.tight_layout()
plt.show()


# %%
# Figure 3: Average Weekday vs Weekend Screen Time (Bar Chart)
# Compares the overall average screen time on weekdays vs weekends
avg_weekday = df['Weekday_Screen_Time_Hours'].mean()
avg_weekend = df['Weekend_Screen_Time_Hours'].mean()

plt.figure(figsize=(8, 5))
plt.bar(['Weekday', 'Weekend'], [avg_weekday, avg_weekend], color=['cornflowerblue', 'salmon'])
plt.title('Average Weekday vs Weekend Screen Time')
plt.ylabel('Screen Time (Hours)')
plt.tight_layout()
plt.show()

# %%
# Figure 4: Proportion of High vs Low Screen Time Usage (Pie Chart)
# Displays the distribution of users categorized as having 'High' or 'Low' usage
usage_counts = df['Usage_Category'].value_counts()

plt.figure(figsize=(6, 6))
plt.pie(usage_counts, labels=usage_counts.index, autopct='%1.1f%%', startangle=140, colors=['gold', 'lightblue'])
plt.title('Distribution of High vs Low Screen Time Usage')
plt.tight_layout()
plt.show()

# %%
# Figure 5: Age Distribution Among Users (Bar Chart)
# Bins the ages and displays the number of users in each age group
age_bins = [0, 18, 25, 35, 45, 55, 65, 100]
age_labels = ['<18', '18-24', '25-34', '35-44', '45-54', '55-64', '65+']
df['Age_Group'] = pd.cut(df['Age'], bins=age_bins, labels=age_labels, right=False)
age_group_counts = df['Age_Group'].value_counts().sort_index()

plt.figure(figsize=(8, 5))
age_group_counts.plot(kind='bar', color='mediumpurple', edgecolor='black')
plt.title('Age Distribution Among Users')
plt.xlabel('Age Group')
plt.ylabel('Number of Users')
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()