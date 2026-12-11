previous_purchases = ["A", "B", "C"]
popular_products = ["A", "D", "B", "E", "F", "G"]

new_products = []

for product in popular_products:
    if product not in previous_purchases:
        new_products.append(product)

print("Previously purchased:", previous_purchases)
print("New-to-customer products:", new_products)
top_three = new_products[:3]
print("Top 3 discovery products:", top_three)